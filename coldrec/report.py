"""Print a table of the finished runs, averaged over seeds.

    uv run python -m coldrec.report --prefix beauty-chrono

Runs that differ only in the seed (the -s<seed> suffix of the run name) share a row; with more
than one seed each cell is the mean with the standard deviation over seeds.
"""

import argparse
import json
import re

import numpy as np

from .train import RUNS_DIR

COLUMNS = ("ndcg@10", "ndcg@10_macro", "ndcg@10_cold", "ndcg@10_tail", "ndcg@10_head", "ndcg@10_cold_per_item", "recall@10")


def rows(prefix: str, part: str):
    """(run name without seed, {column: values over seeds}, best epochs) for each group of runs."""
    groups = {}
    for path in sorted(RUNS_DIR.glob(f"{prefix}*/metrics.json")):
        with open(path) as f:
            m = json.load(f)
        groups.setdefault(re.sub(r"-s\d+$", "", path.parent.name), []).append(m)
    for name, runs in groups.items():
        runs = [m for m in runs if part in m]  # a refit has no validation results
        if not runs:
            continue
        for m in runs:  # runs from before the bucket mean was stored
            m[part].setdefault("ndcg@10_macro", np.mean([m[part][f"ndcg@10_{b}"] for b in ("cold", "tail", "head")]))
        values = {c: np.array([m[part].get(c, np.nan) for m in runs]) for c in COLUMNS}
        yield name, values, [m["best_epoch"] for m in runs if "best_epoch" in m]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", default="", help="only runs whose name starts with this")
    p.add_argument("--part", default="test", choices=("val", "test"))
    args = p.parse_args()
    found = list(rows(args.prefix, args.part))
    several = any(len(v[COLUMNS[0]]) > 1 for _, v, _ in found)
    cell = 15 if several else 13
    width = max([len(name) for name, _, _ in found] + [3])
    header = "  ".join(f"{c.replace('ndcg@10_', ''):>{cell}s}" for c in COLUMNS)
    print(f"{'run':{width}s}  {header}  seeds  epoch")
    for name, values, epochs in found:
        cells = []
        for c in COLUMNS:
            text = f"{values[c].mean():.4f}"
            if len(values[c]) > 1:
                text += f" ±{values[c].std(ddof=1):.4f}"
            cells.append(f"{text:>{cell}s}")
        epoch = f"{np.mean(epochs):5.0f}" if epochs else "    -"
        print(f"{name:{width}s}  {'  '.join(cells)}  {len(values[COLUMNS[0]]):5d}  {epoch}")
