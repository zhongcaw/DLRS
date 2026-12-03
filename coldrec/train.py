"""Train and evaluate one model.

    uv run python -m coldrec.train --dataset beauty --objective next-day --tower sum --text-skip \
        --replay-days 70 --time-order --batch-size 128 --epochs 1
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data, text
from .evaluate import rank_targets, summarize
from .model import TOWERS, ItemTower, SASRec

# Where runs are kept; COLDREC_RUNS points elsewhere, e.g. to compare text encoders side by side.
RUNS_DIR = Path(os.environ.get("COLDREC_RUNS") or Path(__file__).resolve().parent.parent / "runs").resolve()


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def model_score_fn(model: SASRec):
    """Scoring function for rank_targets; an ID-only model cannot recommend unseen items."""
    unseen = ~model.candidates

    def score(hist, lengths, users):
        scores = model.score(hist, lengths)
        return scores.masked_fill(unseen, float("-inf")) if model.tower.kind == "id" else scores

    return score


def evaluate(model: SASRec, eval_set: data.EvalSet, counts: np.ndarray, max_len: int, device):
    """(metrics, (example, item, rank) arrays) for one evaluation set."""
    model.eval()
    id_only = model.tower.kind == "id"
    example, item, rank = rank_targets(
        model_score_fn(model),
        eval_set,
        max_len,
        device,
        # An ID-only model skips history items it has no embedding for and falls back to
        # popularity when nothing is left.
        keep=counts > 0 if id_only else None,
        fallback=torch.log1p(model.tower.counts) if id_only else None,
    )
    return summarize(item, rank, counts), (example, item, rank)


def held_out_examples(inter, split, share: float, seed: int) -> np.ndarray:
    """Mask over the training examples: all examples of a random share of the users."""
    return np.random.default_rng(seed).random(inter.num_users)[split.train.users] < share


def batches_in_time_order(window: np.ndarray, times: np.ndarray, use: np.ndarray, batch_size: int) -> list:
    """(window, example indices) batches that go through the examples oldest first.

    window holds the replay window of each example (0 is the most recent one), times its
    timestamp, and use says which examples to train on. A batch stays inside one window,
    because a window is trained against one state of the catalog.
    """
    batches = []
    for w in np.unique(window)[::-1]:
        rows = np.flatnonzero((window == w) & use)
        rows = rows[np.argsort(times[rows], kind="stable")]
        batches += [(int(w), rows[lo : lo + batch_size]) for lo in range(0, len(rows), batch_size)]
    return batches


def next_item_losses(model, inter, split, args, device):
    """One epoch of batch losses: the next item at every position of every user's sequence."""
    inp, tgt = (torch.as_tensor(a, device=device) for a in data.training_arrays(split.train_seqs, args.max_len))

    def epoch():
        for idx in torch.randperm(len(inp), device=device).split(args.batch_size):
            width = int((tgt[idx] > 0).sum(1).max())  # drop columns that are padding for the whole batch
            yield model.loss(inp[idx, :width], tgt[idx, :width])

    return epoch, None


def next_day_losses(model, inter, split, args, device):
    """One epoch of batch losses: each user's next day of interactions, given the days before.

    With --replay-days, a batch holds examples from one past window and is trained against the
    catalog as it stood when that window started (see data.replay_states), so nothing the model
    is given about an item comes from after the interactions it is asked to predict. --replay
    below 1 trains that share of the batches this way and the rest against the catalog at the
    end of training, which looks ahead.

    The weights are another matter: in a random order they have been fitted on later interactions
    of the same items by the time a batch comes up. With --time-order the batches come oldest
    first, so during the first epoch every batch lies after everything the weights were fitted on.
    """
    hist, lengths = (torch.as_tensor(a, device=device) for a in data.pad_histories(split.train.history, args.max_len))
    targets = torch.as_tensor(data.pad_targets(split.train.targets), device=device)
    if args.replay_days:
        window, counts, available = data.replay_states(inter, split, args.replay_days, args.replay_lag)
        counts = torch.as_tensor(counts, dtype=torch.float32, device=device)
        available = torch.as_tensor(available, device=device)
    else:
        window = np.zeros(len(hist), dtype=np.int64)
    # With --holdout, a random share of the users is left out of training.
    held = held_out_examples(inter, split, args.holdout, args.seed)
    groups = [torch.as_tensor(np.flatnonzero((window == w) & ~held), device=device) for w in np.unique(window)]

    def catalog(w, replayed):
        return {"counts": counts[w], "candidates": available[w]} if replayed else {}

    def epoch():
        if args.time_order:
            batches = [(w, torch.as_tensor(idx, device=device))
                       for w, idx in batches_in_time_order(window, split.train.times, ~held, args.batch_size)]
            order = range(len(batches))
        else:
            batches = []
            for w, group in enumerate(groups):
                # Batch histories of similar length together (ties in random order) to avoid encoding padding.
                by_length = torch.argsort(lengths[group] + torch.rand(len(group), device=device))
                batches += [(w, idx) for idx in group[by_length].split(args.batch_size) if len(idx)]
            order = torch.randperm(len(batches)).tolist()
        for b in order:
            w, idx = batches[b]
            width = int(lengths[idx].max())
            state = catalog(w, bool(args.replay_days) and torch.rand(()).item() < args.replay)
            yield model.next_day_loss(hist[idx, :width], lengths[idx], targets[idx], **state)

    @torch.no_grad()
    def period_metrics(chosen):
        """Loss and ranking metrics of some training examples, without dropout. Each example is
        scored against the catalog of its window, and a target's bucket is its count at that time."""
        model.eval()
        total, ranks, seen = 0.0, [], []
        for w in np.unique(window[chosen]):
            rows = np.flatnonzero((window == w) & chosen)
            state = catalog(w, bool(args.replay_days))
            n, candidates = state.get("counts", model.tower.counts), state.get("candidates", model.candidates)
            for idx in torch.as_tensor(rows, device=device).split(args.batch_size):
                loss = model.next_day_loss(hist[idx, : int(lengths[idx].max())], lengths[idx], targets[idx], **state)
                total += loss.item() * int((targets[idx] > 0).sum())

            def score(h, length, users):
                scores = model._last_scores(h, length, model.tower(state.get("counts")), model.shrink, candidates=candidates)
                return scores.masked_fill(~candidates, float("-inf"))

            history, day = ([part[r] for r in rows] for part in (split.train.history, split.train.targets))
            _, item, rank = rank_targets(score, data.EvalSet(split.train.users[rows], history, day), args.max_len, device)
            ranks.append(rank)
            seen.append(n[torch.as_tensor(item, device=device)].cpu().numpy())
        ranks = np.concatenate(ranks)
        out = summarize(np.arange(len(ranks)), ranks, np.concatenate(seen))  # one count per target
        del out["ndcg@10_cold_per_item"]  # targets are not grouped by item here
        return {"loss": total / len(ranks), **out}

    if not args.holdout:
        return epoch, None
    # As many examples of users that are trained on as there are held-out ones, for comparison.
    trained = np.zeros(len(held), dtype=bool)
    trained[np.random.default_rng(args.seed + 1).choice(np.flatnonzero(~held), held.sum(), replace=False)] = True
    return epoch, lambda: {"held_out": period_metrics(held), "trained_on": period_metrics(trained)}


def optimizer_groups(model, weight_decay: float, id_weight_decay: float) -> list:
    """Parameter groups for AdamW: one weight decay rate for the ID embeddings, another for the other
    weight matrices and embedding tables, none for biases, normalization and single vectors."""
    ids, matrices, others = [], [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (ids if name == "tower.id_emb.weight" else matrices if p.ndim > 1 else others).append(p)
    groups = [(ids, id_weight_decay), (matrices, weight_decay), (others, 0.0)]
    return [{"params": params, "weight_decay": rate} for params, rate in groups if params]


def describe(record: dict) -> str:
    """The lines printed for one epoch."""
    def buckets(m):
        return f"ndcg@10 {m['ndcg@10']:.4f}  cold {m['ndcg@10_cold']:.4f}  tail {m['ndcg@10_tail']:.4f}  head {m['ndcg@10_head']:.4f}"

    loss = f"loss {record['loss']:.4f}  " if "loss" in record else ""
    val = f"val {buckets(record['val'])}  " if "val" in record else ""
    if "shrink" in record:
        val += f"shrink {record['shrink']:g}  "
    lines = [f"epoch {record['epoch']:3d}  {loss}{val}[{record['seconds']:.0f}s]"]
    for key, label in (("held_out", "held-out users"), ("trained_on", "trained-on users")):
        if key in record:
            lines.append(f"    {label:16s}  loss {record[key]['loss']:.4f}  {buckets(record[key])}")
    return "\n".join(lines)


def build_model(args, split: data.Split) -> SASRec:
    """The model a run's options describe, freshly initialized, for the catalog of its split."""
    text_emb = text.item_embeddings(args.dataset, args.text_encoder) if args.tower != "id" else None
    if text_emb is not None and args.text_center:
        text_emb = text.centred(text_emb, split.counts > 0)
    scale = args.text_scale
    if args.text_skip and args.text_scale_matched:  # set from the items seen in training only
        scale = text.matched_scale(args.dataset, args.text_encoder, split.counts > 0, args.text_scale)
    tower = ItemTower(args.tower, split.counts, args.dim, text_emb, args.id_dropout, args.threshold, args.min_count)
    return SASRec(tower, args.dim, args.max_len, args.layers, args.heads, args.dropout, args.text_skip,
                  args.text_query, not args.no_encoder, args.text_mix, args.text_decay, args.text_nearest,
                  args.text_attention, scale)


def load_run(name: str, device="cpu"):
    """(model, options, split) of a finished run, set up to score as it was evaluated."""
    with open(RUNS_DIR / name / "metrics.json") as f:
        results = json.load(f)
    args = parse_args([])  # the defaults of options added after the run
    vars(args).update(results["config"])
    inter = data.load(args.dataset)
    split = data.make_split(inter, args.protocol, refit=bool(args.refit_epochs), gap=args.gap)
    model = build_model(args, split).to(device)
    state = torch.load(RUNS_DIR / name / "model.pt", map_location=device)
    if "tower.id_counts" not in state and not args.replay_days:
        state["tower.id_counts"] = model.tower.counts  # saved before it was kept; only replay changes it
    model.load_state_dict(state)
    model.shrink = results.get("shrink", 1.0)
    return model.eval(), args, split


def save_results(out: Path, model: SASRec, split: data.Split, results: dict, max_len: int, device):
    """Evaluate model on the validation and test periods, where they have examples, into results,
    and write the run's metrics.json and ranks.npz to out."""
    ranks = {}
    for name, eval_set in (("val", split.val), ("test", split.test)):
        if not len(eval_set.history):  # a refit has no validation set, a --gap run no test set
            continue
        results[name], (example, item, rank) = evaluate(model, eval_set, split.counts, max_len, device)
        ranks.update({f"{name}_user": eval_set.users[example], f"{name}_item": item, f"{name}_rank": rank})
        ranks[f"{name}_count"] = split.counts[item]
    if model.tower.kind in ("gate", "threshold"):
        ranks["alpha"] = model.tower.alpha().cpu().numpy()
    np.savez(out / "ranks.npz", **ranks)
    with open(out / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)


def rescore(args) -> dict:
    """The model of the finished run args.rescore, ranking with the factor args.shrink, saved as the
    run args.run_name. The factor plays no part in training, so this is that run's model without
    (or with another) shrink factor, at the cost of an evaluation."""
    model, options, split = load_run(args.rescore)
    model.shrink = args.shrink[0]
    with open(RUNS_DIR / args.rescore / "metrics.json") as f:
        source = json.load(f)
    config = {**vars(options), "shrink": args.shrink, "run_name": args.run_name, "rescore": args.rescore}
    results = {"config": config, "best_epoch": source["best_epoch"], "shrink": model.shrink}
    out = RUNS_DIR / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    save_results(out, model, split, results, options.max_len, "cpu")
    print(json.dumps({k: results[k] for k in ("shrink", "val", "test") if k in results}, indent=2))
    return results


def option_changes(now: dict, saved: dict, defaults: dict = None) -> list:
    """The options in now that differ from the saved config of a finished run, leaving out its name
    (a run can be moved) and options that have no effect in either, such as --replay without
    --replay-days or --epochs in a refit. An option added after the run was made counts as its
    default value there."""
    saved = {**(defaults or {}), **saved}
    inert = {"run_name", "check_done", "rescore", "device"}
    if not now["replay_days"] and not saved.get("replay_days"):
        inert |= {"replay", "replay_lag"}
    if not now["text_skip"] and not saved.get("text_skip"):
        inert |= {"text_decay", "text_nearest", "text_attention", "text_query", "text_mix", "text_scale",
                  "text_scale_matched"}
    if now["refit_epochs"] and saved.get("refit_epochs"):
        inert |= {"epochs", "patience"}
    return [f"--{k.replace('_', '-')}: {saved[k]!r} -> {v!r}" for k, v in now.items()
            if k in saved and k not in inert and saved[k] != v]


def changed_options(args) -> list:
    """option_changes against the finished run of the same name."""
    with open(RUNS_DIR / args.run_name / "metrics.json") as f:
        return option_changes(vars(args), json.load(f)["config"], vars(parse_args([])))


def rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, state: dict):
    """Write the state of an unfinished run, replacing the last one only once it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    torch.save(state, partial)
    os.replace(partial, path)


def run(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)

    inter = data.load(args.dataset)
    split = data.make_split(inter, args.protocol, refit=bool(args.refit_epochs), gap=args.gap)
    model = build_model(args, split).to(device)
    if args.init_from:  # parameters the earlier run did not have keep their initial values
        print(model.load_state_dict(torch.load(RUNS_DIR / args.init_from / "model.pt"), strict=False))
    if args.replay_days and args.replay >= 1:
        # Every batch is replayed, so the ID of an item first seen in the last window is never
        # trained. At evaluation such an item keeps its count but is given no ID.
        last_window = split.train_end - (args.replay_days + args.replay_lag) * data.DAY
        known = np.bincount(inter.item[inter.time < last_window], minlength=inter.num_items + 1)
        model.tower.id_counts.copy_(torch.as_tensor(known, device=device))
        print(f"{int(((split.counts > 0) & (known == 0)).sum())} items first seen in the last window are evaluated without an ID")
    if args.train_only:  # freeze every parameter whose name contains none of the given strings
        for name, param in model.named_parameters():
            param.requires_grad_(any(part in name for part in args.train_only))
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"training {sum(p.numel() for p in trainable):,} of {sum(p.numel() for p in model.parameters()):,} parameters")
    # Decoupled weight decay; with both rates at 0 this is plain Adam.
    optimizer = torch.optim.AdamW(optimizer_groups(model, args.weight_decay, args.id_weight_decay), lr=args.lr)

    losses = next_item_losses if args.objective == "next-item" else next_day_losses
    epoch_losses, period_check = losses(model, inter, split, args, device)
    # With --ema, an exponential moving average of the weights is what gets evaluated and kept.
    average = {k: v.detach().clone() for k, v in model.named_parameters()} if args.ema else None
    best_score, best_epoch, best_shrink, best_state, start = -1.0, 0, args.shrink[0], None, time.time()
    history, model.shrink = [], args.shrink[0]
    # After every epoch an unfinished run leaves a checkpoint; started again with the same options,
    # it goes on from there (a spot instance can be taken away in the middle of a run).
    out = RUNS_DIR / args.run_name
    checkpoint, first = out / "checkpoint.pt", 1
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        changes = option_changes(vars(args), saved["config"], vars(parse_args([])))
        if changes:
            print(f"not resuming from {checkpoint}, made with other options: {changes}")
        else:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            if average is not None:
                average = {k: v.to(device) for k, v in saved["average"].items()}
            best_score, best_epoch, best_shrink, best_state = (
                saved[k] for k in ("best_score", "best_epoch", "best_shrink", "best_state"))
            history, model.shrink = saved["history"], saved["shrink"]
            start = time.time() - saved["seconds"]
            set_rng_state(saved["rng"])
            first = saved["epoch"] + 1
            print(f"resuming after epoch {saved['epoch']} from {checkpoint}", flush=True)
    if period_check is not None and first == 1:  # where the untrained model stands
        history.append({"epoch": 0, **period_check()})
        if not args.refit_epochs:
            history[-1]["val"], _ = evaluate(model, split.val, split.counts, args.max_len, device)
        history[-1]["seconds"] = time.time() - start
        print(describe(history[-1]), flush=True)
    for epoch in range(first, (args.refit_epochs or args.epochs) + 1):
        model.train()
        total, batches = 0.0, 0
        for loss in epoch_losses():
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, batches = total + loss.item(), batches + 1
            if average is not None:
                with torch.no_grad():
                    for k, v in model.named_parameters():
                        average[k].lerp_(v, 1 - args.ema)
        if average is not None:
            live = {k: v.detach().clone() for k, v in model.named_parameters()}
            model.load_state_dict(average, strict=False)
        history.append({"epoch": epoch, "loss": total / batches})
        if not args.refit_epochs:
            # With several --shrink factors, each epoch is validated with all of them and keeps the best.
            by_factor = {}
            for factor in args.shrink:
                model.shrink = factor
                by_factor[factor], _ = evaluate(model, split.val, split.counts, args.max_len, device)
            model.shrink = max(by_factor, key=lambda factor: by_factor[factor].get(args.select, 0.0))
            history[-1]["val"] = by_factor[model.shrink]
            if len(args.shrink) > 1:
                history[-1]["shrink"] = model.shrink
                history[-1]["val_by_shrink"] = {f"{factor:g}": m[args.select] for factor, m in by_factor.items()}
        if device.type == "mps":
            torch.mps.empty_cache()  # batches differ in size, so the cached GPU buffers pile up otherwise
        if period_check is not None:
            history[-1].update(period_check())
        history[-1]["seconds"] = time.time() - start
        print(describe(history[-1]), flush=True)
        # A refit has no validation set: like --select last, it keeps the weights of its last epoch.
        score = float(epoch) if args.refit_epochs or args.select == "last" else history[-1]["val"][args.select]
        if score > best_score:
            best_score, best_epoch, best_shrink = score, epoch, model.shrink
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break
        if average is not None:
            model.load_state_dict(live, strict=False)
        save_checkpoint(checkpoint, {
            "config": vars(args), "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "average": average, "best_score": best_score, "best_epoch": best_epoch, "best_shrink": best_shrink,
            "best_state": best_state, "history": history, "shrink": model.shrink,
            "seconds": time.time() - start, "rng": rng_state()})

    model.load_state_dict(best_state)
    model.shrink = best_shrink
    results = {"config": vars(args), "best_epoch": best_epoch, "train_seconds": round(time.time() - start, 1)}
    results.update({"shrink": best_shrink, "history": history})
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pt")
    save_results(out, model, split, results, args.max_len, device)
    checkpoint.unlink(missing_ok=True)
    print(json.dumps({k: results[k] for k in ("best_epoch", "shrink", "val", "test") if k in results}, indent=2))
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="beauty", choices=sorted(data.DATASETS))
    p.add_argument("--protocol", default="chrono", choices=("chrono", "loo"))
    p.add_argument("--tower", default="gate", choices=TOWERS)
    p.add_argument("--id-dropout", type=float, default=0.0, help="probability of treating an item as new in a step")
    p.add_argument("--threshold", type=int, default=5, help="count at which the threshold tower switches to the ID")
    p.add_argument("--objective", default="next-item", choices=("next-item", "next-day"),
                   help="next-item: every position predicts the following item; next-day (chrono only): the last "
                   "position predicts the user's next day of items, as in the evaluation")
    p.add_argument("--replay-days", type=int, default=0,
                   help="next-day only: length of the past windows whose catalog state is replayed (0 = off)")
    p.add_argument("--replay-lag", type=int, default=0, metavar="DAYS",
                   help="with --replay-days: train each window against the catalog as it stood DAYS before the window "
                   "started, so that training sees items as out of date as the test period will")
    p.add_argument("--replay", type=float, default=1.0,
                   help="share of batches trained against their window's catalog; the rest use the end-of-training catalog")
    p.add_argument("--time-order", action="store_true",
                   help="next-day only: go through the training examples oldest first instead of in a random order; in "
                   "the first epoch every step then predicts interactions later than all those the weights were fitted on")
    p.add_argument("--text-query", action="store_true",
                   help="with --text-skip: let the sequence model's state adjust the query of the text similarity")
    p.add_argument("--text-decay", type=float, default=1.0, metavar="R",
                   help="with --text-skip: weight a history item by R to the power of its age (0 for the most recent) "
                   "in the query of the text similarity; 1 is the plain mean of the history")
    p.add_argument("--text-nearest", type=int, default=0, metavar="K",
                   help="with --text-skip: add each item's largest text similarity to one of the K most recent "
                   "history items to the text similarity (0 = off)")
    p.add_argument("--text-attention", action="store_true",
                   help="with --text-skip: let the Transformer weigh the history items in the text query, starting from "
                   "the --text-decay weights")
    p.add_argument("--text-mix", action="store_true",
                   help="with --text-skip: mix the distribution from the text similarity with the one from the trained "
                   "scores, with a learned gate per user, instead of adding the two scores")
    p.add_argument("--no-encoder", action="store_true",
                   help="ablation: replace the Transformer by one learned vector shared by all users")
    p.add_argument("--min-count", type=int, default=1, help="treat items with fewer training interactions as new")
    p.add_argument("--text-skip", action="store_true",
                   help="next-day only: add the text nearest-neighbour similarity to the scores with a learned scale")
    p.add_argument("--init-from", default=None, help="name of a finished run whose weights to start from")
    p.add_argument("--train-only", nargs="+", default=None, metavar="NAME",
                   help="train only the parameters whose name contains one of these strings, e.g. tower.mask_emb")
    p.add_argument("--text-encoder", default=text.ENCODER, help="sentence encoder of the item texts (cached per encoder)")
    p.add_argument("--text-scale", type=float, default=10.0,
                   help="starting value of the learned weight of the text similarity in the scores")
    p.add_argument("--text-scale-matched", action="store_true",
                   help="start that weight at --text-scale times the default encoder's similarity spread over this "
                   "encoder's, so that another encoder's text starts with the same pull (text.matched_scale)")
    p.add_argument("--text-center", action="store_true",
                   help="subtract the mean text vector of the items seen in training and renormalize (text.centred)")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--max-len", type=int, default=50)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="decoupled weight decay on the weight matrices and embedding tables other than the ID embeddings")
    p.add_argument("--id-weight-decay", type=float, default=0.0, help="decoupled weight decay on the ID embeddings")
    p.add_argument("--holdout", type=float, default=0.0,
                   help="next-day only: leave this share of the users out of training and report, every epoch, the "
                   "loss and NDCG@10 on their training-period examples next to those of users that are trained on")
    p.add_argument("--shrink", type=float, nargs="+", default=[1.0], metavar="FACTOR",
                   help="with --text-skip: factors to multiply the trained part of the scores by when ranking, i.e. "
                   "everything but the text similarity; with several, every epoch is validated with each and the "
                   "best pair of epoch and factor is kept")
    p.add_argument("--refit-epochs", type=int, default=0, metavar="N",
                   help="chrono only: train on the training and validation periods together for exactly N epochs "
                   "(the number selected on validation) and evaluate on test, whose buckets then use the counts "
                   "at the start of the test period")
    p.add_argument("--ema", type=float, default=0.0, help="decay of the weight average to evaluate and keep (0 = off)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=10, help="stop after this many epochs without a better validation score")
    p.add_argument("--select", default="ndcg@10", choices=("ndcg@10", "ndcg@10_macro", "last"),
                   help="validation score for early stopping: over all targets, or the mean of the cold, tail and head "
                   "buckets; last: no early stopping, keep the weights of the last epoch")
    p.add_argument("--gap", action="store_true",
                   help="chrono only, for choosing settings: stop the training data one validation period before the "
                   "validation period, so that validation lies as far behind training as the test period normally "
                   "does; the test set is not evaluated")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--run-name", default=None)
    p.add_argument("--rescore", default=None, metavar="RUN",
                   help="instead of training, rank with the model of the finished run RUN and the first --shrink factor")
    p.add_argument("--check-done", action="store_true",
                   help="instead of training, exit with 1 if the finished run --run-name was made with other options")
    args = p.parse_args(argv)
    assert args.objective == "next-item" or args.protocol == "chrono", "next-day needs the chrono protocol"
    assert not args.holdout or args.objective == "next-day", "the held-out check is implemented for next-day only"
    assert not args.time_order or args.objective == "next-day", "training in time order is implemented for next-day only"
    assert not args.replay_lag or args.replay_days, "--replay-lag shifts the catalog of --replay-days"
    assert not args.refit_epochs or args.protocol == "chrono", "refitting is defined for the chrono protocol"
    assert not args.gap or (args.protocol == "chrono" and not args.refit_epochs), "--gap needs chrono and excludes a refit"
    assert args.select != "last" or len(args.shrink) == 1, "choosing a shrink factor needs a validation score"
    assert args.shrink == [1.0] or args.text_skip or args.rescore, "shrinking changes the ranking only next to the text similarity"
    assert not args.text_mix or args.text_skip, "--text-mix combines the trained scores with --text-skip"
    assert args.text_decay == 1.0 or args.text_skip, "--text-decay shapes the query of --text-skip"
    assert not args.text_nearest or args.text_skip, "--text-nearest adds to the similarity of --text-skip"
    assert not args.text_attention or args.text_skip, "--text-attention weighs the query of --text-skip"
    assert len(args.shrink) == 1 or not args.refit_epochs, "a refit has no validation set to choose the factor on"
    assert not args.replay_days or (args.objective == "next-day" and args.tower not in ("id", "text")), \
        "replay needs the next-day objective and a tower with both an ID and a text path"
    assert not args.text_skip or (args.objective == "next-day" and args.tower != "id"), \
        "the text skip path needs the next-day objective and a tower with a text path"
    if args.run_name is None:
        drop = f"-drop{args.id_dropout}" if args.id_dropout else ""
        thr = f"-k{args.threshold}" if args.tower == "threshold" else ""
        replay = f"-replay{args.replay_days}" if args.replay_days else ""
        day = "-day" if args.objective == "next-day" else ""
        skip = "-skip" if args.text_skip else ""
        args.run_name = f"{args.dataset}-{args.protocol}-{args.tower}{thr}{drop}{replay}{day}{skip}-s{args.seed}"
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.check_done:
        changed = changed_options(args)
        print("\n".join(changed) or "same options")
        sys.exit(1 if changed else 0)
    (rescore if args.rescore else run)(args)
