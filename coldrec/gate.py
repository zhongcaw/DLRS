"""A learned gate between the ID-only SASRec and fusion: how much to trust the ID model, for this
user and this item.

    COLDREC_RUNS=runs/encoders/gte-base uv run python -m coldrec.gate beauty --fusion fusion-earlystop \\
        --select-fusion select/beauty-chrono-fusion-earlystop --shrink 0.5

coldrec.combine mixes the two models' probabilities with a weight that depends on the item's count
alone. Here the weight on the ID model is

    alpha(u, i) = sigmoid(b + w_i . x_i + w_u . x_u + (U x_u) . (V x_i)),

with x_i features of the item (its training count, whether it is new, its count over the last 70
days, its age) and x_u features of the user at the time of the prediction (how many items they have
taken, the share of those that were new to the catalog when they took them, days since their last
item, and how unsure each model is about them). Every feature comes from interactions before the
prediction. The gate starts as the count gate that coldrec.combine chose (runs/<dataset>-chrono-gate),
so that it can only add to it, and the scores log(alpha p_ID + (1 - alpha) p_fusion) are then fitted,
by maximizing the probability of the validation targets, to the predictions that the selection runs
(trained before the validation period) make there. 30% of the validation users are held out: the
number of passes is the one with the best NDCG@10 on them, none if no pass beats the count gate.
The gate is then fitted again to all validation users for that many passes, the retrained runs use
it on the test period, and the result is saved like a run (runs/<run-name>-s<seed>).
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import data
from .combine import log_probs, ndcg, target_ranks
from .evaluate import BUCKETS, _flat_index, bucket_of, summarize
from .train import RUNS_DIR, load_run

ITEM_FEATURES = ("log count", "new item", "log count, last 70 days", "log age in days")
USER_FEATURES = ("log history length", "share of new items taken", "log days since last item",
                 "ID model entropy", "fusion entropy")
RECENT = 70 * data.DAY  # how recent an interaction must be to count as recent, or an item as new


def item_features(inter: data.Interactions, cutoff: int) -> np.ndarray:
    """[num_items + 1, 4] from the interactions before cutoff (the end of a model's training data)."""
    before = inter.time < cutoff
    items, times = inter.item[before], inter.time[before]
    n = np.bincount(items, minlength=inter.num_items + 1)
    recent = np.bincount(items[times >= cutoff - RECENT], minlength=inter.num_items + 1)
    first = np.full(inter.num_items + 1, cutoff, dtype=np.int64)
    np.minimum.at(first, items, times)
    age_days = (cutoff - first) / data.DAY  # 0 for an item never seen
    return np.stack([np.log1p(n), (n == 0).astype(float), np.log1p(recent), np.log1p(age_days)], 1).astype(np.float32)


def user_features(inter: data.Interactions, eval_set: data.EvalSet) -> np.ndarray:
    """[examples, 3]: log(1 + history length), the share of the history's items that were new to
    the catalog (first seen less than 70 days before) when the user took them, and log(1 + days
    from the user's last earlier item to the example). Only the history before each example is used:
    an item's first interaction is never later than any of its interactions."""
    first_seen = np.full(inter.num_items + 1, np.iinfo(np.int64).max)
    np.minimum.at(first_seen, inter.item, inter.time)
    young, times = {}, {}
    for user, items, t in data._per_user(inter):
        young[user] = np.cumsum(t - first_seen[items] < RECENT)
        times[user] = t
    out = np.zeros((len(eval_set.history), 3), dtype=np.float32)
    for e, (user, hist) in enumerate(zip(eval_set.users, eval_set.history)):
        length = len(hist)
        out[e] = (np.log1p(length), young[user][length - 1] / length,
                  np.log1p((eval_set.times[e] - times[user][length - 1]) / data.DAY))
    return out


def entropy(log_p: torch.Tensor) -> torch.Tensor:
    """Entropy of each row's distribution, in nats; items with probability 0 contribute nothing."""
    return -(log_p.exp() * log_p.nan_to_num(0.0, neginf=0.0)).sum(-1)


class Gate(nn.Module):
    """alpha(u, i) = sigmoid(b + w_i . x_i + w_u . x_u + (U x_u) . (V x_i)), on standardized features."""

    def __init__(self, n_user: int, n_item: int, rank: int = 2):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.user, self.item = nn.Linear(n_user, 1, bias=False), nn.Linear(n_item, 1, bias=False)
        self.user_low, self.item_low = nn.Linear(n_user, rank, bias=False), nn.Linear(n_item, rank, bias=False)
        for layer in (self.user, self.item, self.item_low):  # the low-rank term starts at zero
            nn.init.zeros_(layer.weight)
        nn.init.normal_(self.user_low.weight, std=0.01)

    def forward(self, xu: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        """Logits of alpha, [examples, items], for user features [examples, n_user] and item features [items, n_item]."""
        return self.bias + self.user(xu) + self.item(xi).T + self.user_low(xu) @ self.item_low(xi).T


def warm_start(gate: Gate, a: float, b: float, item_mean: torch.Tensor, item_std: torch.Tensor):
    """Make gate the count gate alpha(n) = sigmoid(a log(1 + n) + b) of coldrec.combine, item feature 0
    being log(1 + n) standardized with item_mean and item_std."""
    with torch.no_grad():
        for layer in (gate.user, gate.item, gate.item_low):
            layer.weight.zero_()
        gate.item.weight[0, 0] = a * item_std[0]
        gate.bias.fill_(a * item_mean[0] + b)


def mixture(logit: torch.Tensor, log_id: torch.Tensor, log_fusion: torch.Tensor) -> torch.Tensor:
    """log(alpha p_id + (1 - alpha) p_fusion), with alpha = sigmoid(logit)."""
    return torch.logaddexp(F.logsigmoid(logit) + log_id, F.logsigmoid(-logit) + log_fusion)


class Examples:
    """The two models' log-probabilities on an evaluation set (float16, to fit in memory) and the
    raw user features of its examples."""

    def __init__(self, id_model, fusion, eval_set, inter, batch_size=256):
        log_id, log_fusion, ent = [], [], []
        for _, _, lid, lf in log_probs(id_model, fusion, eval_set, batch_size):
            log_id.append(lid.half())
            log_fusion.append(lf.half())
            ent.append(torch.stack([entropy(lid), entropy(lf)], 1))
        self.log_id, self.log_fusion = torch.cat(log_id), torch.cat(log_fusion)
        self.user_x = torch.cat([torch.as_tensor(user_features(inter, eval_set)), torch.cat(ent)], 1)
        self.eval_set = eval_set

    def subset(self, rows) -> data.EvalSet:
        s = self.eval_set
        return data.EvalSet(s.users[rows], [s.history[r] for r in rows], [s.targets[r] for r in rows])


def loss_sum(gate, examples, rows, xu, xi):
    """(summed negative log-probability of the targets of rows under the mixture, among the items
    the user has not taken before; number of targets). A target the user took before cannot be
    ranked, as in coldrec.evaluate, and is left out."""
    sub = examples.subset(rows)
    scores = mixture(gate(xu[rows], xi), examples.log_id[rows].float(), examples.log_fusion[rows].float())
    seen_rows, seen_cols = _flat_index(sub.history, "cpu")
    scores[seen_rows, seen_cols] = float("-inf")
    scores[:, 0] = float("-inf")
    tgt_rows, tgt_cols = _flat_index(sub.targets, "cpu")
    log_p = scores[tgt_rows, tgt_cols] - scores.logsumexp(-1)[tgt_rows]
    keep = torch.isfinite(log_p)
    return -log_p[keep].sum(), int(keep.sum())


def mean_loss(gate, sets, masks, xi):
    """Mean negative log-probability of the targets of the examples in masks (one per set)."""
    total, count = 0.0, 0
    with torch.no_grad():
        for (examples, xu), mask in zip(sets, masks):
            rows = np.flatnonzero(mask)
            for start in range(0, len(rows), 1024):
                value, n = loss_sum(gate, examples, rows[start : start + 1024], xu, xi)
                total, count = total + value.item(), count + n
    return total / count


def held_out_ndcg(gate, sets, masks, xi):
    """NDCG@10 of the targets of the examples in masks (one per set) under the gated mixture."""
    return ndcg(np.concatenate([gate_ranks(gate, ex, xu, xi, np.flatnonzero(m))[0] for (ex, xu), m in zip(sets, masks)]))


def fit(sets, xi, epochs, train_masks, init=None, held_masks=None, lr=0.01, batch_size=256, seed=0):
    """Fit a Gate to the examples in train_masks (one boolean mask per (Examples, user features) set),
    starting from init(gate) if given. With held_masks, the held-out NDCG@10 before the first pass and
    after every pass is recorded, and the gate of the best one is returned. Returns (gate, curve)."""
    torch.manual_seed(seed)
    gate = Gate(sets[0][1].shape[1], xi.shape[1])
    if init is not None:
        init(gate)
    optimizer = torch.optim.Adam(gate.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    curve, best = [], None
    if held_masks is not None:
        curve.append(held_out_ndcg(gate.eval(), sets, held_masks, xi))
        best = {k: v.clone() for k, v in gate.state_dict().items()}
    for _ in range(epochs):
        gate.train()
        for (examples, xu), mask in zip(sets, train_masks):
            order = rng.permutation(np.flatnonzero(mask))
            for start in range(0, len(order), batch_size):
                optimizer.zero_grad()
                value, n = loss_sum(gate, examples, order[start : start + batch_size], xu, xi)
                (value / n).backward()
                optimizer.step()
        if held_masks is not None:
            curve.append(held_out_ndcg(gate.eval(), sets, held_masks, xi))
            if curve[-1] > max(curve[:-1]):
                best = {k: v.clone() for k, v in gate.state_dict().items()}
    if best is not None:
        gate.load_state_dict(best)
    return gate.eval(), curve


@torch.no_grad()
def gate_ranks(gate, examples, xu, xi, rows=None):
    """(ranks, target items) of the examples in rows (default: all) under the gated mixture."""
    rows = np.arange(len(xu)) if rows is None else rows
    ranks, items = [], []
    for start in range(0, len(rows), 256):
        batch = rows[start : start + 256]
        scores = mixture(gate(xu[batch], xi), examples.log_id[batch].float(), examples.log_fusion[batch].float())
        rank, cols = target_ranks(scores, examples.subset(batch), 0, len(batch))
        ranks.append(rank)
        items.append(cols)
    return np.concatenate(ranks), np.concatenate(items)


@torch.no_grad()
def stream_ranks(gate, id_model, fusion, eval_set, inter, xi, user_mean, user_std, columns=None):
    """(ranks, target items, alpha at each target) on eval_set, from the two models' log-probabilities
    computed batch by batch in full precision (Examples rounds them to float16 to keep a whole
    validation set in memory)."""
    history = torch.as_tensor(user_features(inter, eval_set))
    ranks, items, alphas = [], [], []
    for lo, hi, log_id, log_fusion in log_probs(id_model, fusion, eval_set):
        xu = torch.cat([history[lo:hi], torch.stack([entropy(log_id), entropy(log_fusion)], 1)], 1)
        xu, _, _ = standardize(xu if columns is None else xu[:, columns], user_mean, user_std)
        logit = gate(xu, xi)
        tgt_rows, tgt_cols = _flat_index(eval_set.targets[lo:hi], "cpu")
        alphas.append(torch.sigmoid(logit[tgt_rows, tgt_cols]).numpy())
        rank, cols = target_ranks(mixture(logit, log_id, log_fusion), eval_set, lo, hi)
        ranks.append(rank)
        items.append(cols)
    return np.concatenate(ranks), np.concatenate(items), np.concatenate(alphas)


def standardize(x: torch.Tensor, mean=None, std=None):
    """(standardized x, mean, std); with mean and std given, they are used instead of x's own."""
    mean = x.mean(0) if mean is None else mean
    std = x.std(0).clamp(min=1e-6) if std is None else std
    return (x - mean) / std, mean, std


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset")
    p.add_argument("--fusion", default="fusion", help="retrained runs of fusion: <dataset>-chrono-<fusion>-s<seed>")
    p.add_argument("--select-fusion", required=True, help="selection runs of that fusion model, without the seed")
    p.add_argument("--shrink", type=float, required=True, help="the shrink factor chosen for those runs")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds of the retrained runs")
    p.add_argument("--select-seeds", type=int, nargs="+", default=None, help="seeds of the selection runs (default: --seeds)")
    p.add_argument("--max-epochs", type=int, default=15)
    p.add_argument("--without-confidence", action="store_true",
                   help="leave out the two models' entropies, which depend on how the models are calibrated; "
                   "the retrained models of the test period are more confident than the selection runs")
    p.add_argument("--run-name", default=None, help="default: <dataset>-chrono-gate-learned, with -<variant> for another fusion")
    args = p.parse_args(argv)
    prefix = f"{args.dataset}-chrono"
    variant = args.fusion.removeprefix("fusion").removeprefix("-")
    name = args.run_name or (f"{prefix}-gate-learned" + (f"-{variant}" if variant else "")
                             + ("-noconf" if args.without_confidence else ""))
    columns = [0, 1, 2] if args.without_confidence else [0, 1, 2, 3, 4]
    user_names = [USER_FEATURES[c] for c in columns]
    inter = data.load(args.dataset)

    # Validation: the selection runs' predictions, pooled over their seeds.
    sets = []
    for seed in args.select_seeds or args.seeds:
        id_model, _, split = load_run(f"select/{prefix}-id-s{seed}")
        fusion, _, _ = load_run(f"{args.select_fusion}-s{seed}")
        fusion.shrink = args.shrink
        sets.append(Examples(id_model, fusion, split.val, inter))
    raw_item = torch.as_tensor(item_features(inter, split.train_end))
    xi, item_mean, item_std = standardize(raw_item)
    xu_all, user_mean, user_std = standardize(torch.cat([s.user_x for s in sets])[:, columns])
    bounds = np.cumsum([0] + [len(s.user_x) for s in sets])
    sets = [(s, xu_all[bounds[k] : bounds[k + 1]]) for k, s in enumerate(sets)]
    users = np.unique(np.concatenate([s.eval_set.users for s, _ in sets]))
    held_users = np.random.default_rng(0).choice(users, size=int(0.3 * len(users)), replace=False)
    held = [np.isin(s.eval_set.users, held_users) for s, _ in sets]
    everyone = [np.ones(len(xu), bool) for _, xu in sets]

    # Start from the count gate coldrec.combine chose; the held-out users decide how far to move from it.
    with open(RUNS_DIR / f"{prefix}-gate{'-' + variant if variant else ''}-s{args.seeds[0]}" / "metrics.json") as f:
        count = json.load(f)["config"]["gate"]
    init = lambda gate: warm_start(gate, count["a"], count["b"], item_mean, item_std)
    _, curve = fit(sets, xi, args.max_epochs, [~h for h in held], init, held)
    epochs = int(np.argmax(curve))  # 0: the count gate itself
    comparison = {"count gate": curve[0], "learned gate": max(curve)}
    print(f"held-out validation NDCG@10 by pass (0: the count gate a = {count['a']:g}, b = {count['b']:g}): "
          f"{np.round(curve, 4).tolist()}; best after {epochs} passes")

    gate, _ = fit(sets, xi, epochs, everyone, init)
    weights = {"bias": round(gate.bias.item(), 3),
               **{f: round(w, 3) for f, w in zip(user_names, gate.user.weight[0].tolist())},
               **{f: round(w, 3) for f, w in zip(ITEM_FEATURES, gate.item.weight[0].tolist())}}
    print("gate fitted to all validation users:", weights)

    # Test: the retrained runs, with item features as of the end of their training data.
    for seed in args.seeds:
        id_model, _, split = load_run(f"{prefix}-id-s{seed}")
        fusion, _, _ = load_run(f"{prefix}-{args.fusion}-s{seed}")
        xi_test, _, _ = standardize(torch.as_tensor(item_features(inter, split.train_end)), item_mean, item_std)
        ranks, items, alpha = stream_ranks(gate, id_model, fusion, split.test, inter, xi_test, user_mean, user_std,
                                           columns)
        test = summarize(items, ranks, split.counts)
        bucket = bucket_of(split.counts[items])
        mean_alpha = {b: round(float(alpha[bucket == k].mean()), 3) for k, (b, _, _) in enumerate(BUCKETS)}
        out = RUNS_DIR / f"{name}-s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        config = {"dataset": args.dataset, "id": f"{prefix}-id-s{seed}", "fusion": f"{prefix}-{args.fusion}-s{seed}",
                  "selected_on": {"seeds": args.select_seeds or args.seeds, "id": f"select/{prefix}-id",
                                  "fusion": args.select_fusion, "shrink": args.shrink},
                  "epochs": epochs, "held_out_ndcg_by_pass": curve, "held_out_ndcg": comparison,
                  "count_gate": count, "weights": weights,
                  "gate": {k: v.tolist() for k, v in gate.state_dict().items()},
                  "features": {"user": user_names, "item": ITEM_FEATURES},
                  "mean_alpha_on_targets": mean_alpha}
        with open(out / "metrics.json", "w") as f:
            json.dump({"config": config, "test": test}, f, indent=2)
        example_users = np.repeat(split.test.users, [len(t) for t in split.test.targets])
        np.savez(out / "ranks.npz", test_user=example_users, test_item=items, test_rank=ranks, test_count=split.counts[items])
        print(f"seed {seed}: test NDCG@10 {test['ndcg@10']:.4f}  cold {test['ndcg@10_cold']:.4f}  "
              f"tail {test['ndcg@10_tail']:.4f}  head {test['ndcg@10_head']:.4f}  mean alpha on targets {mean_alpha}")


if __name__ == "__main__":
    main()
