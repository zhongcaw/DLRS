"""Choose the settings of a model from its selection runs.

    uv run python -m coldrec.choose select/beauty-chrono-fusion-random
    uv run python -m coldrec.choose "select/beauty-chrono-fusion-decay1=--text-decay 1" \\
                                    "select/beauty-chrono-fusion-decay0.7=--text-decay 0.7"

The runs runs/<name>-s<seed> were trained on the training period alone and scored on the
validation period after it (with --gap, on one that lies as far behind the training data as the
test period does). The validation score of every pair of epoch and shrink factor is averaged over
the seeds, and the best pair is printed as options for the final runs, for example

    --epochs 1 --shrink 0.5

With several candidates, each written as <name>=<the options that set it apart> and listed from
the plainest to the most elaborate, one is chosen by the score of its best pair, and its own
options are printed in front.

What is not needed is not chosen: a pair without shrinking (factor 1) is preferred when it is
within one standard error of the best pair, and among the candidates the first one that is within
one standard error of the best one is taken. A setting is only worth having when validation can
tell it apart from a plainer one.
"""

import argparse
import json
import re
import sys

import numpy as np

from .train import RUNS_DIR


def pair_scores(metrics: dict) -> dict:
    """{(epoch, factor): validation score} of one finished run."""
    select = metrics["config"]["select"]
    assert select != "last", "a run that keeps its last epoch has no validation score to choose by"
    out = {}
    for record in metrics["history"]:
        if record["epoch"] == 0 or "val" not in record:
            continue
        by_factor = record.get("val_by_shrink") or {metrics["config"].get("shrink", [1.0])[0]: record["val"][select]}
        for factor, score in by_factor.items():
            out[record["epoch"], float(factor)] = score
    return out


def choose(runs: list) -> tuple:
    """((epochs, factor), {pair: (mean, standard error)}) over the pairs that every run has."""
    shared = set.intersection(*(set(r) for r in runs))
    assert shared, "the runs have no epoch and factor in common"
    stats = {}
    for pair in sorted(shared):
        scores = np.array([r[pair] for r in runs])
        stats[pair] = (scores.mean(), scores.std(ddof=1) / np.sqrt(len(scores)) if len(scores) > 1 else 0.0)
    best = max(stats, key=lambda pair: stats[pair][0])
    mean, error = stats[best]
    plain = [pair for pair in stats if pair[1] == 1.0 and stats[pair][0] >= mean - error]
    return (max(plain, key=lambda pair: stats[pair][0]) if plain else best), stats


def choose_candidate(results: list) -> int:
    """Index of the candidate to use, given the (mean, standard error) of each one's chosen pair:
    the first one within one standard error of the best."""
    mean, error = max(results)
    return next(i for i, result in enumerate(results) if result[0] >= mean - error)


def seed_runs(name: str) -> list:
    """pair_scores of every finished seed of a setting."""
    stem = name.split("/")[-1]
    paths = [path for path in sorted(RUNS_DIR.glob(f"{name}-s*/metrics.json"))
             if re.fullmatch(r"-s\d+", path.parent.name[len(stem) :])]  # its seeds, not <name>-small-s0
    assert paths, f"no finished runs {name}-s<seed>"
    runs = []
    for path in paths:
        with open(path) as f:
            runs.append(pair_scores(json.load(f)))
    return runs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("candidates", nargs="+", metavar="NAME[=OPTIONS]", help="run name without the seed, relative to runs/")
    args = p.parse_args(argv)
    chosen = []  # per candidate: (options, (epochs, factor), (mean, standard error))
    for candidate in args.candidates:
        name, _, options = candidate.partition("=")
        runs = seed_runs(name)
        pair, stats = choose(runs)
        chosen.append((options, pair, stats[pair]))
        for (epoch, factor), (mean, error) in stats.items():  # the report goes to stderr, the options to stdout
            if epoch == pair[0]:
                mark = "  <- best of this setting" if factor == pair[1] else ""
                print(f"{name}: epoch {epoch}, factor {factor:g}: {mean:.4f} ±{error:.4f} over {len(runs)} run(s){mark}", file=sys.stderr)
    options, (epochs, factor), _ = chosen[choose_candidate([result for _, _, result in chosen])]
    picked = f"{options} --epochs {epochs} --shrink {factor:g}".strip()
    print(f"chosen: {picked}", file=sys.stderr)
    print(picked)


if __name__ == "__main__":
    main()
