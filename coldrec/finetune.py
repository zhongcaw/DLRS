"""Fine-tune the sentence encoder of the item texts on what users took one after the other.

The pretrained encoder places two items close when their texts read alike. Fine-tuned, it should
place them close when the same users take them, which is what the fusion model needs from the
text of an item it has no interactions for. The training pairs are two items one user took one
right after the other, both in the training period of the selection split, before the validation
period starts: neither the validation nor the test period shapes the encoder, for the selection
runs and the retrained runs alike. Within the training period the encoder is fitted on all of it,
as the item vectors and the ID embeddings of the fusion model are.

The loss is contrastive with the other pairs of the batch as negatives (InfoNCE, both ways): an
item has to pick the item that followed it among the batch's items. A batch item that is the same
item as the right answer, or as the item itself, is left out of the negatives.

The encoder is saved as a directory that --text-encoder takes like a Hugging Face name; its item
vectors are cached under the directory's name (text.item_embeddings). How far apart the pairs of
the validation period are, before and after, is printed and saved with it (models/<name>/
coldrec_finetune.json): for each such pair, the rank of the second item among all items by text
similarity to the first.

    uv run python -m coldrec.finetune beauty --encoder thenlper/gte-base --device cuda
"""

import argparse
import dataclasses
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data, text

MODELS_DIR = Path("models")


def consecutive_pairs(inter: data.Interactions, start: int, end: int, window: int = 1) -> np.ndarray:
    """[P, 2] item pairs (a, b): b came at most `window` interactions after a for one user, both in
    the time range [start, end), and a != b."""
    keep = (inter.time >= start) & (inter.time < end)
    if not keep.any():
        return np.zeros((0, 2), dtype=np.int64)
    part =dataclasses.replace(inter, user=inter.user[keep], item=inter.item[keep], time=inter.time[keep])
    pairs = []
    for _, items, _ in data._per_user(part):
        for k in range(1, window + 1):
            a, b = items[:-k], items[k:]
            pairs.append(np.stack([a[a != b], b[a != b]], 1))
    return np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=np.int64)


def contrastive_loss(za: torch.Tensor, zb: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
    """InfoNCE both ways over a batch of pairs with unit vectors za, zb [B, dim] of items a, b [B]:
    each a has to pick its b among the batch's b's, and each b its a among the a's. A column that is
    the same item as the answer or as the row's own item is not a negative."""
    other = ~torch.eye(len(a), dtype=torch.bool, device=a.device)
    logits = scale * za @ zb.T
    not_ab = other & ((b[None, :] == b[:, None]) | (b[None, :] == a[:, None]))
    not_ba = other & ((a[None, :] == a[:, None]) | (a[None, :] == b[:, None]))
    target = torch.arange(len(a), device=a.device)
    forward = F.cross_entropy(logits.masked_fill(not_ab, float("-inf")), target)
    backward = F.cross_entropy(logits.T.masked_fill(not_ba, float("-inf")), target)
    return (forward + backward) / 2


@torch.no_grad()
def pair_ranks(emb: torch.Tensor, pairs: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """For each pair (a, b): the rank (0 = first) of b among all items 1..N by similarity to a,
    with a itself left out. emb is [N + 1, dim], unit rows, row 0 padding."""
    ranks = []
    for lo in range(0, len(pairs), chunk):
        a = torch.as_tensor(pairs[lo : lo + chunk, 0], device=emb.device)
        b = torch.as_tensor(pairs[lo : lo + chunk, 1], device=emb.device)
        sims = emb[a] @ emb.T
        sims[:, 0] = float("-inf")
        sims[torch.arange(len(a)), a] = float("-inf")
        ranks.append((sims > sims[torch.arange(len(a)), b][:, None]).sum(1).cpu().numpy())
    return np.concatenate(ranks) if ranks else np.zeros(0, dtype=np.int64)


def rank_summary(ranks: np.ndarray) -> dict:
    return {"pairs": int(len(ranks)), "recall@10": float((ranks < 10).mean()),
            "recall@100": float((ranks < 100).mean()), "mrr": float((1.0 / (ranks + 1)).mean())}


def encode_all(model, texts: list, batch_size: int) -> torch.Tensor:
    emb = model.encode(texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True,
                       show_progress_bar=False).float()
    return torch.cat([torch.zeros(1, emb.shape[1], device=emb.device), emb])


def finetune(args) -> dict:
    from sentence_transformers import SentenceTransformer  # slow import, only needed here
    from sentence_transformers.util import batch_to_device

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    inter = data.load(args.dataset)
    t1, t2 = data.chrono_cutoffs(inter.time)
    train_pairs = consecutive_pairs(inter, int(inter.time.min()), t1, args.window)
    val_pairs = consecutive_pairs(inter, t1, t2, 1)
    if len(val_pairs) > args.check_pairs:
        val_pairs = val_pairs[rng.choice(len(val_pairs), args.check_pairs, replace=False)]
    prefix = text.prefix(args.encoder)
    texts = [prefix + t for t in data.load_item_texts(args.dataset)]
    print(f"{len(train_pairs):,} training pairs before the validation period, {len(val_pairs):,} validation pairs to check")

    out = Path(args.out or MODELS_DIR / f"{args.dataset}-{args.encoder.rsplit('/', 1)[-1]}-ft")
    # Every --checkpoint-every steps the training state is saved next to the output; started again
    # with the same options, the run goes on from there (a spot instance can be taken away). The
    # batches come in the same order, as the shuffling is seeded, so the trained ones are skipped.
    checkpoint = out.with_name(out.name + ".checkpoint.pt")
    options = {k: getattr(args, k) for k in ("dataset", "encoder", "window", "epochs", "batch_size", "lr", "scale",
                                             "check_pairs", "max_steps", "seed")}
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False) if checkpoint.exists() else None
    if saved is not None and saved["options"] != options:
        print(f"not resuming from {checkpoint}, made with other options")
        saved = None

    model = SentenceTransformer(args.encoder, device=str(device))
    model.max_seq_length = min(model.max_seq_length, text.MAX_TOKENS)
    model.eval()
    before = saved["before"] if saved else rank_summary(pair_ranks(encode_all(model, texts, args.batch_size), val_pairs))
    print("validation pairs before:", json.dumps(before), flush=True)

    steps = args.epochs * math.ceil(len(train_pairs) / args.batch_size)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    warmup = max(1, int(0.1 * steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (steps - s) / max(1, steps - warmup))))
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    step, start, running, resume = 0, time.time(), [], 0
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng"])
        resume, start = saved["step"], time.time() - saved["seconds"]
        print(f"resuming after step {resume} from {checkpoint}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_pairs))
        for lo in range(0, len(order), args.batch_size):
            batch = train_pairs[order[lo : lo + args.batch_size]]
            if len(batch) < 2 or step == steps:
                continue
            if step < resume:  # trained before the interruption
                step += 1
                continue
            features = batch_to_device(model.tokenize([texts[i - 1] for i in np.concatenate([batch[:, 0], batch[:, 1]])]), device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                z = model(features)["sentence_embedding"]
            z = F.normalize(z.float(), dim=-1)
            a, b = (torch.as_tensor(batch[:, k], device=device) for k in (0, 1))
            loss = contrastive_loss(z[: len(batch)], z[len(batch) :], a, b, args.scale)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            step += 1
            running.append(loss.item())
            if step % 100 == 0 or step == steps:
                print(f"step {step}/{steps}  loss {np.mean(running):.4f}  [{time.time() - start:.0f}s]", flush=True)
                running = []
            if step % args.checkpoint_every == 0 and step < steps:
                partial = checkpoint.with_name(checkpoint.name + ".partial")
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"options": options, "step": step, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                            "scaler": scaler.state_dict(), "rng": torch.get_rng_state(), "before": before,
                            "seconds": time.time() - start}, partial)
                os.replace(partial, checkpoint)

    model.eval()
    after = rank_summary(pair_ranks(encode_all(model, texts, args.batch_size), val_pairs))
    print("validation pairs after: ", json.dumps(after), flush=True)
    model.save(str(out))
    info = {"base": args.encoder, "dataset": args.dataset, "train_end": t1, "train_pairs": int(len(train_pairs)),
            "window": args.window, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "scale": args.scale, "seed": args.seed, "seconds": round(time.time() - start, 1),
            "validation_pairs_before": before, "validation_pairs_after": after}
    with open(out / text.FINETUNE_INFO, "w") as f:
        json.dump(info, f, indent=2)
    checkpoint.unlink(missing_ok=True)
    print(f"saved {out}; use --text-encoder {out}")
    return info


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dataset", choices=["beauty", "toys", "ml-1m"])
    p.add_argument("--encoder", default=text.ENCODER, help="the pretrained encoder to start from")
    p.add_argument("--out", default=None, help="default: models/<dataset>-<encoder>-ft")
    p.add_argument("--window", type=int, default=1, help="pair an item with up to this many items after it")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64, help="pairs per batch; the other pairs are the negatives")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--scale", type=float, default=20.0, help="inverse temperature of the similarities")
    p.add_argument("--check-pairs", type=int, default=20000, help="validation pairs to rank before and after")
    p.add_argument("--max-steps", type=int, default=None, help="stop after this many batches (for a quick check)")
    p.add_argument("--checkpoint-every", type=int, default=200, help="steps between saves of the training state")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


if __name__ == "__main__":
    finetune(parse_args())
