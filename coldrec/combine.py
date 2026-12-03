"""Combine the ID-only SASRec with the fusion model, or with item popularity.

    uv run python -m coldrec.combine beauty --select-fusion select/beauty-chrono-fusion-decay0.5-near5 --shrink 0.5
    uv run python -m coldrec.combine beauty --popularity
    uv run python -m coldrec.combine ml-1m --fusion fusion-earlystop --select-fusion select/ml-1m-chrono-fusion-earlystop \
        --shrink 2 --select-seeds 0

Both models give a distribution over the items for a user; the combined score of item i is

    alpha(n_i) * p_id(i) + (1 - alpha(n_i)) * p_fusion(i),   alpha(n) = sigmoid(a log(1 + n) + b),

where n_i is the item's number of interactions so far. The ID model cannot score an item it has
never seen, so new items rank by the fusion model alone, scaled by 1 - alpha(0). With a > 0 the ID
model counts more for frequent items, with a < 0 for rare ones, and with a = 0 the gate is a plain
weighted ensemble, the same weight for every item.

A weight that grows with the count also favours popular items, so --popularity gives the baseline
that does only that: the ID model alone, scoring log p_id(i) + beta log(1 + n_i).

The pair (a, b), or beta, is chosen on the validation period with the selection runs, which were
trained on the training period alone, by NDCG@10 averaged over the seeds. As coldrec.choose does
with any setting, the plainer form is kept when validation cannot tell it apart: the best plain
ensemble (a = 0), or beta = 0, when it is within one standard error of the best value. The
retrained runs then use the chosen value on the test period, and the result is saved like a run
(runs/<run-name>-s<seed>). --plain, the ablation of the count, allows a = 0 only. --fusion picks
another variant of fusion to combine with, such as fusion-earlystop, and --select-seeds the seeds
that have selection runs, when there are fewer of them than retrained runs.
"""

import argparse
import json

import numpy as np
import torch

from .choose import choose_candidate
from .data import pad_histories
from .evaluate import _flat_index, summarize
from .train import RUNS_DIR, load_run

SLOPES = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
GRID = [(a, b) for a in SLOPES for b in (-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0)]
FUSION_ONLY, ID_ONLY = (0.0, -30.0), (0.0, 30.0)
BETAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)


def id_distribution(model, hist, lengths):
    """Log of the ID-only model's distribution over the items it has an ID for, given histories of
    those items alone, as coldrec.train.evaluate gives them to it. A user with an empty history
    gets the popularity ranking."""
    scores = torch.log1p(model.tower.counts).expand(len(hist), -1).clone()
    rows = lengths > 0
    if rows.any():
        scores[rows] = model.score(hist[rows], lengths[rows])
    return scores.masked_fill(~model.candidates, float("-inf")).log_softmax(-1)


def gate_scores(gate, log_id, log_fusion, log_count):
    """log(alpha p_id + (1 - alpha) p_fusion) for gate = (a, b). The mixture is computed in log
    space, which keeps the order of close scores that probabilities would round together."""
    a, b = gate
    logit = a * log_count + b
    logsigmoid = torch.nn.functional.logsigmoid
    return torch.logaddexp(logsigmoid(logit) + log_id, logsigmoid(-logit) + log_fusion)


def popularity_scores(beta, log_id, log_fusion, log_count):
    """log p_id + beta log(1 + n); the fusion model is not used."""
    return log_id + beta * log_count


@torch.no_grad()
def log_probs(id_model, fusion, eval_set, batch_size=256):
    """Yield (lo, hi, log_id, log_fusion) for consecutive batches of eval_set: the log-probabilities
    over the catalog that the ID model and the fusion model (None if fusion is None) give examples
    lo..hi-1.

    Each model reads the histories as coldrec.train.evaluate gives them to it: the most recent
    items, as many as it was trained on, and for the ID model only the items it has an ID for.
    """
    id_hist, id_lengths = pad_histories(eval_set.history, id_model.pos_emb.num_embeddings,
                                        keep=id_model.candidates.cpu().numpy())
    if fusion is not None:
        hist, lengths = pad_histories(eval_set.history, fusion.pos_emb.num_embeddings)
    for lo in range(0, len(id_hist), batch_size):
        hi = min(lo + batch_size, len(id_hist))
        id_n = torch.as_tensor(id_lengths[lo:hi])
        log_id = id_distribution(id_model, torch.as_tensor(id_hist[lo:hi, : max(1, int(id_n.max()))]), id_n)
        log_fusion = None
        if fusion is not None:
            n = torch.as_tensor(lengths[lo:hi]).clamp(min=1)
            log_fusion = fusion.score(torch.as_tensor(hist[lo:hi, : int(n.max())]), n).log_softmax(-1)
        yield lo, hi, log_id, log_fusion


def target_ranks(scores, eval_set, lo, hi):
    """(rank of every target, target items) of examples lo..hi-1 under scores [hi-lo, num_items + 1],
    as coldrec.evaluate.rank_targets ranks them: the user's earlier items and the other targets of the
    same example are left out, and ties count against the target. scores is changed in place."""
    seen_rows, seen_cols = _flat_index(eval_set.history[lo:hi], "cpu")
    tgt_rows, tgt_cols = _flat_index(eval_set.targets[lo:hi], "cpu")
    scores[:, 0] = float("-inf")
    scores[seen_rows, seen_cols] = float("-inf")
    target = scores[tgt_rows, tgt_cols]
    scores[tgt_rows, tgt_cols] = float("-inf")
    return (1 + (scores[tgt_rows] >= target.unsqueeze(1)).sum(1)).numpy(), tgt_cols.numpy()


@torch.no_grad()
def combined_ranks(id_model, fusion, eval_set, score, params, batch_size=256):
    """({param: rank of every target}, target items) on eval_set, ranking by
    score(param, log_id, log_fusion, log_count) for every param (see log_probs and target_ranks);
    fusion can be None when score does not use it."""
    log_count = torch.log1p(id_model.tower.counts)
    ranks, items = {p: [] for p in params}, []
    for lo, hi, log_id, log_fusion in log_probs(id_model, fusion, eval_set, batch_size):
        for param in params:
            rank, cols = target_ranks(score(param, log_id, log_fusion, log_count), eval_set, lo, hi)
            ranks[param].append(rank)
        items.append(cols)
    return {p: np.concatenate(r) for p, r in ranks.items()}, np.concatenate(items)


def ndcg(rank, k=10):
    return float(np.where(rank <= k, 1.0 / np.log2(1.0 + rank), 0.0).mean())


def label(param):
    """'a,b' for a gate, 'beta' for a popularity term."""
    return ",".join(f"{x:g}" for x in (param if isinstance(param, tuple) else (param,)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("--fusion", default="fusion", help="retrained runs to combine with: <dataset>-chrono-<fusion>-s<seed>")
    p.add_argument("--select-fusion", help="selection runs of that fusion model, without the seed")
    p.add_argument("--shrink", type=float, help="the shrink factor chosen for those runs")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds of the retrained runs")
    p.add_argument("--select-seeds", type=int, nargs="+", default=None, help="seeds of the selection runs (default: --seeds)")
    p.add_argument("--plain", action="store_true", help="the same weight for every item (a = 0)")
    p.add_argument("--popularity", action="store_true", help="the ID model with a popularity term instead of fusion")
    p.add_argument("--run-name", default=None,
                   help="default: <dataset>-chrono-gate, with -<variant> for another fusion and -plain, or -id-pop")
    args = p.parse_args(argv)
    if not args.popularity and (args.select_fusion is None or args.shrink is None):
        p.error("combining with fusion needs --select-fusion and --shrink")
    prefix = f"{args.dataset}-chrono"
    select_seeds = args.select_seeds or args.seeds
    if args.popularity:
        score, grid, plain, extremes = popularity_scores, list(BETAS), [0.0], {}
        name = f"{prefix}-id-pop"
    else:
        score, grid = gate_scores, [g for g in GRID if g[0] == 0.0 or not args.plain]
        plain, extremes = [g for g in grid if g[0] == 0.0], {"fusion alone": FUSION_ONLY, "ID model alone": ID_ONLY}
        variant = args.fusion.removeprefix("fusion").removeprefix("-")
        name = f"{prefix}-gate" + (f"-{variant}" if variant else "") + ("-plain" if args.plain else "")
    name = args.run_name or name
    params = grid + list(extremes.values())

    def models(seed, select):
        """(ID model, fusion model or None, split): the selection runs or the retrained runs."""
        id_model, _, split = load_run(f"{'select/' if select else ''}{prefix}-id-s{seed}")
        if args.popularity:
            return id_model, None, split
        fusion, _, _ = load_run(f"{args.select_fusion}-s{seed}" if select else f"{prefix}-{args.fusion}-s{seed}")
        if select:
            fusion.shrink = args.shrink
        return id_model, fusion, split

    per_seed = []
    for seed in select_seeds:
        id_model, fusion, split = models(seed, select=True)
        ranks, _ = combined_ranks(id_model, fusion, split.val, score, params)
        per_seed.append({g: ndcg(r) for g, r in ranks.items()})
    scores = {g: np.array([s[g] for s in per_seed]) for g in params}
    mean = {g: float(v.mean()) for g, v in scores.items()}

    def stats(g):  # (mean, standard error over the seeds)
        return mean[g], (scores[g].std(ddof=1) / np.sqrt(len(scores[g])) if len(scores[g]) > 1 else 0.0)

    best, plainest = max(grid, key=mean.get), max(plain, key=mean.get)
    chosen = (plainest, best)[choose_candidate([stats(plainest), stats(best)])]
    print(f"validation NDCG@10, mean and standard error over {len(select_seeds)} seed(s):")
    for text, g in extremes.items():
        print(f"  {text:28s} {mean[g]:.4f} ±{stats(g)[1]:.4f}")
    if args.popularity:
        for beta in grid:
            print(f"  beta = {beta:4g}                  {mean[beta]:.4f} ±{stats(beta)[1]:.4f}")
        print(f"  chosen: beta = {chosen:g}")
    else:
        for a in sorted({g[0] for g in grid}):
            g = max((g for g in grid if g[0] == a), key=mean.get)
            print(f"  slope a = {a:4g}, best b = {g[1]:2g}  {mean[g]:.4f} ±{stats(g)[1]:.4f}")
        print(f"  chosen: a = {chosen[0]:g}, b = {chosen[1]:g}")
        weights = {n: float(torch.sigmoid(torch.tensor(chosen[0] * np.log1p(n) + chosen[1]))) for n in (0, 1, 5, 20, 100, 500)}
        print("  weight on the ID model by count:", {n: round(w, 2) for n, w in weights.items()})

    for seed in args.seeds:
        id_model, fusion, split = models(seed, select=False)
        ranks, items = combined_ranks(id_model, fusion, split.test, score, [chosen])
        test = summarize(items, ranks[chosen], split.counts)
        config = {"dataset": args.dataset, "id": f"{prefix}-id-s{seed}",
                  "selected_on": {"seeds": select_seeds, "id": f"select/{prefix}-id"}}
        if args.popularity:
            config["popularity"] = {"beta": chosen}
        else:
            config.update(fusion=f"{prefix}-{args.fusion}-s{seed}", gate={"a": chosen[0], "b": chosen[1]})
            config["selected_on"].update(fusion=args.select_fusion, shrink=args.shrink)
        out = RUNS_DIR / f"{name}-s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "metrics.json", "w") as f:
            json.dump({"config": config, "test": test, "validation": {label(g): list(stats(g)) for g in params}}, f, indent=2)
        example_users = np.repeat(split.test.users, [len(t) for t in split.test.targets])
        np.savez(out / "ranks.npz", test_user=example_users, test_item=items, test_rank=ranks[chosen],
                 test_count=split.counts[items])
        print(f"seed {seed}: test NDCG@10 {test['ndcg@10']:.4f}  cold {test['ndcg@10_cold']:.4f}  "
              f"tail {test['ndcg@10_tail']:.4f}  head {test['ndcg@10_head']:.4f}")


if __name__ == "__main__":
    main()
