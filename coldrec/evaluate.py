"""Full-catalog ranking metrics, overall and by the target item's training count."""

import numpy as np
import torch

from .data import EvalSet, pad_histories

# (name, lowest count, highest count) of the target item's number of training interactions
BUCKETS = (("cold", 0, 0), ("tail", 1, 20), ("head", 21, None))


def bucket_of(counts: np.ndarray) -> np.ndarray:
    """Index into BUCKETS for each count."""
    return np.digitize(counts, [lo for _, lo, _ in BUCKETS[1:]])


def _flat_index(arrays: list, device):
    """(row, item) index tensors covering every item of every array in the list."""
    rows = np.repeat(np.arange(len(arrays)), [len(a) for a in arrays])
    return torch.as_tensor(rows, device=device), torch.as_tensor(np.concatenate(arrays), device=device)


@torch.no_grad()
def rank_targets(score_fn, eval_set: EvalSet, max_len, device, keep=None, fallback=None, batch_size=256):
    """Rank every target among all items the user has not interacted with before.

    score_fn(hist [B, L], lengths [B], users [B]) -> scores [B, num_items + 1], higher is better.
    Earlier items of the user and the other targets of the same example are removed from
    the ranking; ties count against the target. keep (a boolean mask over item ids) drops
    other items from the histories first; an example whose history is then empty is
    scored with fallback [num_items + 1].

    Returns arrays with one entry per target: example index, item, rank (1 = best).
    """
    hist, lengths = pad_histories(eval_set.history, max_len, keep)
    out_example, out_item, out_rank = [], [], []
    for lo in range(0, len(hist), batch_size):
        hi = min(lo + batch_size, len(hist))
        n = torch.as_tensor(lengths[lo:hi], device=device)
        h = torch.as_tensor(hist[lo:hi, : max(1, int(lengths[lo:hi].max()))], device=device)
        users = torch.as_tensor(eval_set.users[lo:hi], device=device)
        scores = score_fn(h, n.clamp(min=1), users).float()
        if (n == 0).any():
            assert fallback is not None, "empty history and no fallback scores"
            scores[n == 0] = fallback
        scores[:, 0] = float("-inf")

        seen_rows, seen_cols = _flat_index(eval_set.history[lo:hi], device)
        tgt_rows, tgt_cols = _flat_index(eval_set.targets[lo:hi], device)
        scores[seen_rows, seen_cols] = float("-inf")
        tgt_scores = scores[tgt_rows, tgt_cols]
        assert not torch.isnan(tgt_scores).any(), "NaN score"
        scores[tgt_rows, tgt_cols] = float("-inf")
        rank = 1 + (scores[tgt_rows] >= tgt_scores.unsqueeze(1)).sum(1)

        out_example.append(tgt_rows.cpu().numpy() + lo)
        out_item.append(tgt_cols.cpu().numpy())
        out_rank.append(rank.cpu().numpy())
    return np.concatenate(out_example), np.concatenate(out_item), np.concatenate(out_rank)


def summarize(items: np.ndarray, ranks: np.ndarray, counts: np.ndarray, k: int = 10) -> dict:
    """NDCG@k and Recall@k over all targets and per bucket, plus per-bucket target counts."""
    hit = ranks <= k
    ndcg = np.where(hit, 1.0 / np.log2(1.0 + ranks), 0.0)
    bucket = bucket_of(counts[items])
    out = {"n": int(len(ranks)), f"ndcg@{k}": float(ndcg.mean()), f"recall@{k}": float(hit.mean())}
    for b, (name, _, _) in enumerate(BUCKETS):
        sel = bucket == b
        out[f"n_{name}"] = int(sel.sum())
        out[f"ndcg@{k}_{name}"] = float(ndcg[sel].mean()) if sel.any() else float("nan")
        out[f"recall@{k}_{name}"] = float(hit[sel].mean()) if sel.any() else float("nan")
    # The buckets' shares differ between evaluation windows; their plain mean does not depend on them.
    out[f"ndcg@{k}_macro"] = float(np.nanmean([out[f"ndcg@{k}_{name}"] for name, _, _ in BUCKETS]))
    # Cold traffic is concentrated on few items, so also average per cold item.
    cold = bucket == 0
    if cold.any():
        _, inverse = np.unique(items[cold], return_inverse=True)
        per_item = np.bincount(inverse, weights=ndcg[cold]) / np.bincount(inverse)
        out[f"ndcg@{k}_cold_per_item"] = float(per_item.mean())
    return out
