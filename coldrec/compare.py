"""Paired bootstrap over test users: is run A better than run B?

    uv run python -m coldrec.compare beauty-chrono-gate-s0 beauty-chrono-id-s0
"""

import argparse

import numpy as np

from .evaluate import BUCKETS, bucket_of
from .train import RUNS_DIR


def paired_bootstrap(users, diff, n_boot=10000, seed=0):
    """Mean of diff over targets, with a 95% interval and two-sided p-value from resampling users."""
    _, user_idx = np.unique(users, return_inverse=True)
    total = np.bincount(user_idx, weights=diff)
    size = np.bincount(user_idx).astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, 200):  # in chunks, to keep memory small
        pick = rng.integers(0, len(total), size=(min(200, n_boot - start), len(total)))
        means[start : start + len(pick)] = total[pick].sum(1) / size[pick].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return diff.mean(), low, high, p


def load(run, part):
    z = np.load(RUNS_DIR / run / "ranks.npz")
    rank = z[f"{part}_rank"]
    ndcg = np.where(rank <= 10, 1.0 / np.log2(1.0 + rank), 0.0)
    return z[f"{part}_user"], z[f"{part}_item"], z[f"{part}_count"], ndcg


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--part", default="test", choices=("val", "test"))
    args = p.parse_args()
    users, items, counts, a = load(args.run_a, args.part)
    users_b, items_b, _, b = load(args.run_b, args.part)
    assert np.array_equal(users, users_b) and np.array_equal(items, items_b), "runs were not evaluated on the same targets"
    bucket = bucket_of(counts)
    print(f"NDCG@10 of {args.run_a} minus {args.run_b} ({args.part})")
    for name, sel in [("all", np.ones(len(a), bool))] + [(n, bucket == i) for i, (n, _, _) in enumerate(BUCKETS)]:
        mean, low, high, pval = paired_bootstrap(users[sel], (a - b)[sel])
        print(f"  {name:5s} {mean:+.4f}  95% CI [{low:+.4f}, {high:+.4f}]  p = {pval:.4f}  ({int(sel.sum()):,} targets)")
