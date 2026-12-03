"""Download, parse, and embed a dataset, then print its split statistics.

    uv run python -m coldrec.prepare --dataset beauty
"""

import argparse
from datetime import datetime, timezone

import numpy as np

from . import data, text
from .evaluate import BUCKETS, bucket_of


def describe(name: str) -> None:
    inter = data.load(name)
    t1, t2 = data.chrono_cutoffs(inter.time)
    split = data.chrono_split(inter)
    day = lambda t: datetime.fromtimestamp(int(t), timezone.utc).date()
    print(f"{name}: {inter.num_users:,} users, {inter.num_items:,} items, {len(inter.item):,} interactions")
    print(f"chronological split: train < {day(t1)}, validation < {day(t2)}, test <= {day(inter.time.max())}")
    new = int((split.counts[1:] == 0).sum())
    print(f"items with no training interaction: {new} ({new / inter.num_items:.1%} of the catalog)")
    for part, window in (("val", (inter.time >= t1) & (inter.time < t2)), ("test", inter.time >= t2)):
        eval_set = getattr(split, part)
        targets = np.concatenate(eval_set.targets)
        shares = np.bincount(bucket_of(split.counts[targets]), minlength=len(BUCKETS)) / len(targets)
        print(
            f"{part}: {int(window.sum()):,} interactions, of which {len(targets):,} have earlier history"
            f" ({len(eval_set.users):,} examples); "
            + ", ".join(f"{b[0]} {s:.1%}" for b, s in zip(BUCKETS, shares))
        )
    texts = data.load_item_texts(name)
    words = np.array([len(t.split()) for t in texts])
    print(f"item text: median {int(np.median(words))} words, {np.mean(words == 0):.2%} empty")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="beauty", choices=sorted(data.DATASETS))
    args = p.parse_args()
    data.prepare(args.dataset)
    describe(args.dataset)
    emb = text.item_embeddings(args.dataset)
    print(f"text embeddings: {emb.shape[0] - 1:,} items x {emb.shape[1]} dims ({text.ENCODER})")
