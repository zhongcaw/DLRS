"""Non-sequential baselines.

    uv run python -m coldrec.baselines --dataset beauty --protocol chrono

  popularity       rank items by their number of training interactions
  text-knn         rank items by cosine similarity between their text embedding and the mean
                   text embedding of the user's history (no training)
  text-knn-recent  the same with a history item weighted by R to the power of its age, so that
                   the most recent items count most, and optionally plus the item's largest
                   similarity to one of the last few history items; the variant with the best
                   validation NDCG@10 is used
  bpr-mf           matrix factorization trained with the BPR loss; users without training
                   interactions get the popularity ranking, and unseen items are never recommended

With --refit, each baseline makes its choices (the text query, BPR-MF's number of epochs) on the
validation period as usual, is then retrained on training + validation, and is tested.
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from . import data, text
from .evaluate import rank_targets, summarize
from .train import RUNS_DIR, pick_device

# Candidates for text-knn-recent: (weight per step of age, number of recent items for the nearest one)
RECENT = [(decay, nearest) for nearest in (0, 5) for decay in (1.0, 0.85, 0.7, 0.5, 0.3)][1:]


def popularity_fn(counts: torch.Tensor):
    scores = torch.log1p(counts)
    return lambda hist, lengths, users: scores.expand(len(hist), -1).clone()


def text_knn_fn(text_emb: torch.Tensor, decay: float = 1.0, nearest: int = 0):
    def score(hist, lengths, users):
        scores = text.history_query(text_emb, hist, lengths, decay) @ text_emb.T
        return scores + text.nearest_similarity(text_emb, hist, lengths, nearest) if nearest else scores

    return score


def recent_text_knn(text_emb: torch.Tensor, split: data.Split, max_len, device, candidates=RECENT, select_emb=None):
    """(scoring function, what was chosen): text_knn_fn with the decay and nearest that validate best.
    select_emb, if given, are the text vectors to choose with (centred on the selection split)."""
    select_emb = text_emb if select_emb is None else select_emb

    def validation(candidate):
        _, item, rank = rank_targets(text_knn_fn(select_emb, *candidate), split.val, max_len, device)
        return summarize(item, rank, split.counts)["ndcg@10"]

    decay, nearest = max(candidates, key=validation)
    return text_knn_fn(text_emb, decay, nearest), {"decay": decay, "nearest": nearest}


def bpr_mf_fn(split: data.Split, num_users, device, dim=64, lr=1e-3, reg=1e-4, batch_size=4096,
              epochs=300, patience=10, seed=0, max_len=50, fixed_epochs=None):
    """Train BPR-MF with early stopping on validation NDCG@10, or for exactly fixed_epochs without
    looking at validation; returns (scoring function, number of epochs it kept)."""
    torch.manual_seed(seed)
    counts = torch.as_tensor(split.counts, dtype=torch.float32, device=device)
    users = torch.as_tensor(np.repeat(split.train_users, [len(s) for s in split.train_seqs]), device=device)
    items = torch.as_tensor(np.concatenate(split.train_seqs), device=device)
    seen_items = torch.nonzero(counts > 0).squeeze(1)
    known_user = torch.zeros(num_users, dtype=torch.bool, device=device)
    known_user[users] = True

    user_emb = torch.nn.Embedding(num_users, dim, device=device)
    item_emb = torch.nn.Embedding(len(counts), dim, device=device)
    for emb in (user_emb, item_emb):
        torch.nn.init.normal_(emb.weight, std=0.01)
    optimizer = torch.optim.Adam([*user_emb.parameters(), *item_emb.parameters()], lr=lr)
    popularity = torch.log1p(counts)

    @torch.no_grad()
    def score(hist, lengths, batch_users):
        scores = user_emb(batch_users) @ item_emb.weight.T
        scores[:, counts == 0] = float("-inf")
        scores[~known_user[batch_users]] = popularity
        return scores

    best, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, (fixed_epochs or epochs) + 1):
        for idx in torch.randperm(len(users), device=device).split(batch_size):
            u, pos = user_emb(users[idx]), item_emb(items[idx])
            # Uniform negatives; a sampled item the user did interact with is rare enough to ignore.
            neg = item_emb(seen_items[torch.randint(len(seen_items), (len(idx),), device=device)])
            loss = -F.logsigmoid((u * pos).sum(-1) - (u * neg).sum(-1)).mean()
            loss = loss + reg * (u.pow(2).sum() + pos.pow(2).sum() + neg.pow(2).sum()) / len(idx)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if fixed_epochs:  # no validation: keep the last epoch
            best_epoch, best_state = epoch, (user_emb.weight.detach().clone(), item_emb.weight.detach().clone())
            continue
        _, item, rank = rank_targets(score, split.val, max_len, device)
        ndcg = summarize(item, rank, split.counts)["ndcg@10"]
        if ndcg > best:
            best, best_epoch = ndcg, epoch
            best_state = (user_emb.weight.detach().clone(), item_emb.weight.detach().clone())
        elif epoch - best_epoch >= patience:
            break
    with torch.no_grad():
        user_emb.weight.copy_(best_state[0])
        item_emb.weight.copy_(best_state[1])
    return score, best_epoch


def bpr_mf(split, selection, num_users, device, max_len, refit):
    """(scoring function, what was chosen): BPR-MF, retrained for its validation-chosen epochs with refit."""
    score, epochs = bpr_mf_fn(selection, num_users, device, max_len=max_len)
    if refit:
        score, _ = bpr_mf_fn(split, num_users, device, max_len=max_len, fixed_epochs=epochs)
    return score, {"epochs": epochs}


def run(args) -> dict:
    device = pick_device(args.device)
    inter = data.load(args.dataset)
    split = data.make_split(inter, args.protocol, refit=args.refit)
    selection = data.make_split(inter, args.protocol) if args.refit else split  # where choices are made
    counts = torch.as_tensor(split.counts, dtype=torch.float32, device=device)
    raw = text.item_embeddings(args.dataset, args.text_encoder)
    if args.text_center:  # centred on the items each split has seen
        select_emb = torch.as_tensor(text.centred(raw, selection.counts > 0), device=device)
        raw = text.centred(raw, split.counts > 0)
    text_emb = torch.as_tensor(raw, device=device)
    if not args.text_center:
        select_emb = text_emb
    baselines = {  # name: (scoring function, what was chosen for it)
        "popularity": lambda: (popularity_fn(counts), {}),
        "text-knn": lambda: (text_knn_fn(text_emb), {}),
        "text-knn-recent": lambda: recent_text_knn(text_emb, selection, args.max_len, device, select_emb=select_emb),
        "bpr-mf": lambda: bpr_mf(split, selection, inter.num_users, device, args.max_len, args.refit),
    }
    results = {}
    for name in args.only or baselines:
        fn, chosen = baselines[name]()
        results[name], ranks = {**chosen, "refit": args.refit, "text_encoder": args.text_encoder,
                                "text_center": args.text_center}, {}
        for part, eval_set in (("val", split.val), ("test", split.test)):
            if not len(eval_set.history):  # a refit has no validation set
                continue
            example, item, rank = rank_targets(fn, eval_set, args.max_len, device)
            results[name][part] = summarize(item, rank, split.counts)
            ranks.update({f"{part}_user": eval_set.users[example], f"{part}_item": item, f"{part}_rank": rank})
            ranks[f"{part}_count"] = split.counts[item]
        out = RUNS_DIR / f"{args.dataset}-{args.protocol}-{name}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "ranks.npz", **ranks)
        with open(out / "metrics.json", "w") as f:
            json.dump(results[name], f, indent=2)
        test = results[name]["test"]
        print(
            f"{name:15s} test ndcg@10 {test['ndcg@10']:.4f}  cold {test['ndcg@10_cold']:.4f}"
            f"  tail {test['ndcg@10_tail']:.4f}  head {test['ndcg@10_head']:.4f}  {chosen or ''}",
            flush=True,
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="beauty", choices=sorted(data.DATASETS))
    p.add_argument("--protocol", default="chrono", choices=("chrono", "loo"))
    p.add_argument("--max-len", type=int, default=50)
    p.add_argument("--text-encoder", default=text.ENCODER, help="sentence encoder of the item texts")
    p.add_argument("--text-center", action="store_true", help="centre the text vectors on the items seen in training")
    p.add_argument("--device", default="auto")
    p.add_argument("--refit", action="store_true",
                   help="chrono only: make choices on validation, then retrain on training + validation and test")
    p.add_argument("--only", nargs="+", default=None, metavar="NAME",
                   choices=("popularity", "text-knn", "text-knn-recent", "bpr-mf"), help="run only these baselines")
    run(p.parse_args())
