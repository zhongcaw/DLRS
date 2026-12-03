"""Examples of recommendations, by product title: the user's last items, the item they took next,
and the top items of the ID-only SASRec, the fusion model and their mix.

    COLDREC_RUNS=runs/encoders/gte-base uv run python -m coldrec.qualitative beauty --fusion fusion-earlystop

The examples are test examples of one seed's retrained runs: a few whose target is a new item that
the mix ranks among its top five, and one whose target is a frequent item. The mix uses the gate
that coldrec.combine chose (runs/<dataset>-chrono-gate<-variant>-s<seed>).
"""

import argparse
import json

import numpy as np
import torch

from . import data
from .combine import gate_scores, log_probs
from .train import RUNS_DIR, load_run


def title(text: str, width: int = 60) -> str:
    """The title part of an item text (title, brand, category, description joined by '. ')."""
    head = text.split(". ")[0].strip()
    return head if len(head) <= width else head[: width - 1] + "…"


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("--fusion", default="fusion", help="retrained runs of fusion: <dataset>-chrono-<fusion>-s<seed>")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--new", type=int, default=3, help="examples whose target is a new item")
    p.add_argument("--top", type=int, default=5)
    args = p.parse_args(argv)
    prefix = f"{args.dataset}-chrono"
    variant = args.fusion.removeprefix("fusion").removeprefix("-")
    with open(RUNS_DIR / f"{prefix}-gate{'-' + variant if variant else ''}-s{args.seed}" / "metrics.json") as f:
        gate = json.load(f)["config"]["gate"]
    id_model, _, split = load_run(f"{prefix}-id-s{args.seed}")
    fusion, _, _ = load_run(f"{prefix}-{args.fusion}-s{args.seed}")
    texts = [""] + data.load_item_texts(args.dataset)
    log_count = torch.log1p(id_model.tower.counts)
    test = split.test

    # Score every test example once, keep the top items of each model for the candidates.
    shown, new_found, head_found = [], 0, 0
    order = np.random.default_rng(args.seed).permutation(len(test.targets))
    rank_of = np.empty(len(order), dtype=np.int64)
    rank_of[order] = np.arange(len(order))
    for lo, hi, log_id, log_fusion in log_probs(id_model, fusion, test):
        scores = {"ID only": log_id, "fusion": log_fusion,
                  "mix": gate_scores((gate["a"], gate["b"]), log_id, log_fusion, log_count)}
        for row in range(hi - lo):
            e = lo + row
            seen = np.concatenate([test.history[e], [0]])
            target = test.targets[e]
            new = split.counts[target] == 0
            tops = {}
            for name, s in scores.items():
                s = s[row].clone()
                s[seen] = float("-inf")
                tops[name] = torch.topk(s, args.top).indices.numpy()
            hit_new = new.any() and np.isin(target[new], tops["mix"]).any()
            hit_head = (split.counts[target] > 20).all() and np.isin(target, tops["mix"]).any()
            if (hit_new and new_found < args.new) or (hit_head and head_found < 1):
                shown.append((rank_of[e], e, tops))
                new_found += bool(hit_new)
                head_found += bool(hit_head and not hit_new)
        if new_found >= args.new and head_found >= 1:
            break
    for _, e, tops in sorted(shown):
        print(f"--- user {test.users[e]}, {len(test.history[e])} earlier items; last three:")
        for item in test.history[e][-3:]:
            print(f"      {title(texts[item])}  [{split.counts[item]} training interactions]")
        for item in test.targets[e]:
            print(f"    next: {title(texts[item])}  [{split.counts[item]} training interactions]")
        for name, items in tops.items():
            marks = ["*" if item in test.targets[e] else " " for item in items]
            print(f"    top {args.top}, {name}:")
            for mark, item in zip(marks, items):
                print(f"     {mark} {title(texts[item])}  [{split.counts[item]}]")


if __name__ == "__main__":
    main()
