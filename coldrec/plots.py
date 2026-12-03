"""Figures for the report: PNG and PDF in runs/figures/, each with a CSV of the plotted numbers.

    uv run python -m coldrec.plots --dataset beauty

  buckets  NDCG@10 of every finished run, by cold / tail / head target
  ranks    share of targets ranked in the top k, for every k, by bucket and model
  gate     with --gate-run: the learned gate value of a "gate" tower run (an early form of the model)
           against the item's count
  curves   with --curves-run: NDCG@10 after every epoch of a run trained with --holdout, for users it
           trained on, users it left out, and the validation period
"""

import argparse
import csv
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

from . import data
from .evaluate import BUCKETS, bucket_of
from .train import RUNS_DIR

FIGURES_DIR = RUNS_DIR / "figures"

# Ink, chrome, and series colors (validated for a white page), and one CSS pixel in points.
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, CONTEXT = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
PX = 72 / 96
DATASET_NAMES = {"beauty": "Amazon Beauty", "toys": "Amazon Toys & Games", "ml-1m": "MovieLens-1M"}

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1 * PX,
        "axes.labelcolor": INK_2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 1 * PX,
        "ytick.major.width": 1 * PX,
        "grid.color": GRID,
        "grid.linewidth": 1 * PX,
        "pdf.fonttype": 42,
    }
)

# Label of each run, by its name without dataset, protocol and seed, in display order; the
# ablations and combinations of the chosen fusion model (roles) follow.
LABELS = {
    "popularity": "Popularity",
    "bpr-mf": "BPR-MF",
    "text-knn": "Text nearest-neighbour",
    "text-knn-recent": "Text nearest-neighbour, recent",
    "id": "SASRec, ID only",
    "id-pop": "SASRec, ID only + popularity",
    "fusion": "Fusion, one pass in time order",
    "fusion-random": "Fusion, random order, one epoch",
    "fusion-earlystop": "Fusion, random order, early stop",
}
TRAINED = list(LABELS).index("id")  # runs from here on are trained sequence models
# The training regimes of fusion, named as scripts/run_recipe.sh names their runs, and as labels call them.
REGIMES = {"fusion": "one-pass", "fusion-random": "random-order", "fusion-earlystop": "early-stop"}
ABLATIONS = {"noshrink": "no shrink factor", "noid": "no IDs", "noenc": "no Transformer", "noskip": "no text similarity",
             "noreplay": "no replay"}


def gate_of(regime: str) -> str:
    """Name of the runs that combine the ID-only SASRec with the fusion model of a regime."""
    return "gate" + regime.removeprefix("fusion")


def roles(regime: str) -> dict:
    """{stem: label} of the ablations and combinations of the fusion model of a regime, in display order."""
    kind = REGIMES[regime]
    out = {f"{regime}-{key}": f"{kind.capitalize()} fusion, {text}" for key, text in ABLATIONS.items()}
    out[gate_of(regime) + "-plain"] = f"ID only + {kind} fusion, one weight"
    out[gate_of(regime)] = f"ID only + {kind} fusion, by count"
    learned = "gate-learned" + regime.removeprefix("fusion")  # coldrec.gate
    out[learned + "-noconf"] = f"ID only + {kind} fusion, learned gate"
    out[learned] = f"ID only + {kind} fusion, learned gate with confidence"
    return out


def regime_of(dataset: str, protocol: str) -> str:
    """The training regime of fusion chosen on validation, as scripts/run_recipe.sh records it."""
    path = RUNS_DIR / f"{dataset}-{protocol}-regime"
    return path.read_text().strip() if path.exists() else "fusion"


def line_series(regime: str):
    """(stem, color, marker) of the models drawn as lines: color and marker follow the model."""
    return ((gate_of(regime), BLUE, "o"), (regime, ORANGE, "s"), ("text-knn-recent", AQUA, "^"), ("id", CONTEXT, "D"))


def describe(stem: str, regime: str = "fusion"):
    """(sort key, label, is the proposed model) for a run name without dataset, protocol and seed. The
    proposed model combines the ID-only SASRec with the fusion model of the chosen regime."""
    labels = {**LABELS, **roles(regime)}
    order = list(labels).index(stem) if stem in labels else len(labels)
    return (order, stem), labels.get(stem, stem), stem == gate_of(regime)


def finished_runs(dataset: str, protocol: str) -> dict:
    """{run name without seed: [run directories, one per seed]}, in display order, without the
    ablations and combinations of the fusion models of the regimes that were not chosen."""
    regime = regime_of(dataset, protocol)
    others = {stem for r in REGIMES if r != regime for stem in roles(r)}
    prefix = f"{dataset}-{protocol}-"
    runs = {}
    for path in sorted(RUNS_DIR.glob(prefix + "*/metrics.json")):
        stem = re.sub(r"-s\d+$", "", path.parent.name[len(prefix) :])
        if stem not in others:
            runs.setdefault(stem, []).append(path.parent)
    return dict(sorted(runs.items(), key=lambda kv: describe(kv[0], regime)[0]))


def _panel(ax, title):
    ax.set_title(title, loc="left", fontsize=8, color=INK, fontweight="bold", pad=6)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, labelsize=7)
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def _model_axis(ax, stems, regime):
    """Rows are models, top to bottom in display order; the proposed model is set in bold."""
    ax.set_ylim(len(stems) - 0.4, -0.6)
    ax.set_yticks(range(len(stems)), [describe(s, regime)[1] for s in stems])
    for tick, stem in zip(ax.get_yticklabels(), stems):
        tick.set_color(INK if describe(stem, regime)[2] else INK_2)
        tick.set_fontweight("bold" if describe(stem, regime)[2] else "normal")


def _bar(ax, y, width, height, color):
    """A horizontal bar from zero with a 4px rounded data end and a square baseline end."""
    box = ax.get_window_extent()
    x_per_px = (ax.get_xlim()[1] - ax.get_xlim()[0]) / box.width
    y_per_px = abs(ax.get_ylim()[1] - ax.get_ylim()[0]) / box.height
    radius = 4 * ax.figure.dpi / 96 * x_per_px
    if width > 2 * radius:
        ax.add_patch(
            FancyBboxPatch(
                (0, y - height / 2), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
                mutation_aspect=y_per_px / x_per_px, facecolor=color, edgecolor="none",
            )
        )
        width = width / 2  # the square half that covers the rounded corners at the baseline
    ax.add_patch(Rectangle((0, y - height / 2), width, height, facecolor=color, edgecolor="none"))


def _save(fig, name, rows):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    with open(FIGURES_DIR / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {FIGURES_DIR / name}.png, .pdf, .csv")


def _subtitle(dataset, protocol, part, runs, regime):
    seeds = sorted({len(dirs) for stem, dirs in runs.items() if describe(stem, regime)[0][0] >= TRAINED})
    seeds = f"{seeds[0]} seed{'s' if seeds[0] > 1 else ''}" if len(seeds) == 1 else "mixed seeds"
    split = "time-based split" if protocol == "chrono" else "leave-one-out"
    return f"{DATASET_NAMES[dataset]}, {split}, {part} set, {seeds} per trained model"


def plot_buckets(dataset, protocol, part):
    regime = regime_of(dataset, protocol)
    runs = finished_runs(dataset, protocol)
    stems = list(runs)
    panels = [("All targets", "ndcg@10")] + [
        (f"{name.capitalize()} ({lo}" + ("" if lo == hi else f"–{hi}" if hi else "+") + ")", f"ndcg@10_{name}")
        for name, lo, hi in BUCKETS
    ]
    values = {}
    for stem, dirs in runs.items():
        metrics = [json.load(open(d / "metrics.json"))[part] for d in dirs]
        values[stem] = {key: float(np.mean([m[key] for m in metrics])) for _, key in panels}

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5, 0.19 * len(stems) + 1.08), sharey=True)
    fig.subplots_adjust(left=0.30, right=0.975, top=1 - 0.70 / fig.get_figheight(), bottom=0.28 / fig.get_figheight(), wspace=0.22)
    fig.text(0.012, 1 - 0.16 / fig.get_figheight(), "NDCG@10 by how often the target item was seen in training",
             fontsize=9, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 1 - 0.32 / fig.get_figheight(), _subtitle(dataset, protocol, part, runs, regime), fontsize=7.5, color=INK_2, va="top")
    _model_axis(axes[0], stems, regime)
    fig.canvas.draw()
    widest = max(tick.get_window_extent().width for tick in axes[0].get_yticklabels()) / fig.bbox.width
    fig.subplots_adjust(left=max(0.30, widest + 0.03))  # room for the longest model name
    fig.canvas.draw()
    for ax, (title, key) in zip(axes, panels):
        _panel(ax, title)
        top = max(values[s][key] for s in stems)
        ax.set_xlim(0, max(top, 1e-9) * 1.5)  # headroom for the value label of the longest bar
        ax.xaxis.set_major_locator(plt.MaxNLocator(3, min_n_ticks=2))
        ax.xaxis.set_major_formatter(lambda v, _: "0" if v == 0 else f"{v:.3f}".rstrip("0"))
        for row, stem in enumerate(stems):
            proposed = describe(stem, regime)[2]
            v = values[stem][key]
            _bar(ax, row, v, 0.62, BLUE if proposed else CONTEXT)
            if proposed or v == top:  # label only the proposed model and the best run of the panel
                ax.text(v, row, f" {v:.4f}", va="center", ha="left", fontsize=6.5, color=INK_2)
    rows = [{"model": describe(s, regime)[1], **{title: round(values[s][key], 5) for title, key in panels}} for s in stems]
    _save(fig, f"{dataset}-{protocol}-buckets-{part}", rows)


def plot_ranks(dataset, protocol, part):
    regime = regime_of(dataset, protocol)
    runs = finished_runs(dataset, protocol)
    series = [(stem, color, marker) for stem, color, marker in line_series(regime)
              if stem in runs and all((d / "ranks.npz").exists() for d in runs[stem])]
    num_items = data.load(dataset).num_items
    ks = np.unique(np.round(np.logspace(0, np.log10(num_items), 240)).astype(int))
    cutoffs = [k for k in (10, 100, 1000) if k <= num_items]
    marked = np.searchsorted(ks, cutoffs)
    share = {}  # (stem, bucket index) -> share of targets with rank <= k, for every k
    for stem, _, _ in series:
        per_seed = []
        for d in runs[stem]:
            z = np.load(d / "ranks.npz")
            rank, bucket = z[f"{part}_rank"], bucket_of(z[f"{part}_count"])
            per_seed.append([np.searchsorted(np.sort(rank[bucket == b]), ks, side="right") / max(1, (bucket == b).sum())
                             for b in range(len(BUCKETS))])
        for b, row in enumerate(np.mean(per_seed, axis=0)):
            share[stem, b] = row

    fig, axes = plt.subplots(1, len(BUCKETS), figsize=(5.5, 2.95), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.62, bottom=0.155, wspace=0.10)
    fig.text(0.012, 0.975, "Share of targets ranked in the top k, by how often the item was seen in training",
             fontsize=9, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.915, _subtitle(dataset, protocol, part, runs, regime) + "; markers at k = " + ", ".join(f"{k:,}" for k in cutoffs),
             fontsize=7.5, color=INK_2, va="top")
    handles = [
        Line2D([], [], color=color, linewidth=2 * PX, marker=marker, markersize=8 * PX, markeredgecolor="white",
               markeredgewidth=0, label=describe(stem, regime)[1])
        for stem, color, marker in series
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.885), ncols=2, frameon=False,
               fontsize=7.5, labelcolor=INK_2, handlelength=2.2, columnspacing=1.6, labelspacing=0.35)
    for b, (ax, (name, _, _)) in enumerate(zip(axes, BUCKETS)):
        ax.set_title(f"{name.capitalize()} targets", loc="left", fontsize=8, color=INK, fontweight="bold", pad=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, labelsize=7)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_xscale("log")
        ax.set_xlim(1, num_items)
        ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1K", "10K"])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
        ax.axvline(10, color=AXIS, linewidth=1 * PX, zorder=1)  # the cutoff of the reported metrics
        ax.text(10, 1.0, " top 10", fontsize=6.5, color=MUTED, va="top", ha="left")
        for stem, color, marker in series:
            y = share[stem, b]
            ax.plot(ks, y, color=color, linewidth=2 * PX, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.plot(ks[marked], y[marked], linestyle="none", marker=marker, markersize=10 * PX, markerfacecolor=color,
                    markeredgecolor="white", markeredgewidth=2 * PX, zorder=4, clip_on=False)
    axes[0].set_ylabel("Targets ranked in the top k", fontsize=8)
    axes[1].set_xlabel("Rank cutoff k (log scale)", fontsize=8)
    rows = [
        {"model": describe(stem, regime)[1], "bucket": BUCKETS[b][0],
         **{f"top {k:,}": round(float(share[stem, b][i]), 4) for k, i in zip(cutoffs, marked)}}
        for stem, _, _ in series
        for b in range(len(BUCKETS))
    ]
    _save(fig, f"{dataset}-{protocol}-ranks-{part}", rows)


def plot_gate(dataset, protocol, run):
    alpha = np.load(RUNS_DIR / run / "ranks.npz")["alpha"][1:]
    counts = data.make_split(data.load(dataset), protocol).counts[1:]
    edges = [0, 1, 2, 3, 5, 9, 17, 33, 65, 129]
    names = ["0", "1", "2", "3–4", "5–8", "9–16", "17–32", "33–64", "65–128", "129+"]
    which = np.digitize(counts, edges[1:])
    rows = []
    for b, name in enumerate(names):
        a = alpha[which == b]
        if len(a):
            q25, q50, q75 = np.quantile(a, [0.25, 0.5, 0.75])
            rows.append({"training interactions": name, "items": int(len(a)), "median gate": round(float(q50), 4),
                         "25th percentile": round(float(q25), 4), "75th percentile": round(float(q75), 4)})
    x = np.arange(len(rows))
    median = np.array([r["median gate"] for r in rows])

    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.17)
    fig.text(0.012, 0.975, "Learned gate value by how often the item was seen in training", fontsize=9, fontweight="bold",
             color=INK, va="top")
    fig.text(0.012, 0.905, f"Median and middle half of the items in each group; {DATASET_NAMES[dataset]}, run {run}",
             fontsize=7.5, color=INK_2, va="top")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0, labelsize=7.5)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.fill_between(x, [r["25th percentile"] for r in rows], [r["75th percentile"] for r in rows], color=BLUE, alpha=0.10, linewidth=0)
    ax.plot(x, median, color=BLUE, linewidth=2 * PX, solid_capstyle="round", solid_joinstyle="round", marker="o",
            markersize=10 * PX, markeredgecolor="white", markeredgewidth=2 * PX)
    for i in (0, len(rows) - 1):  # label only the two ends: new items and the most popular ones
        ax.text(x[i], median[i] + 0.05, f"{median[i]:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK_2)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xticks(x, [r["training interactions"] for r in rows])
    ax.set_xlabel("Training interactions with the item (0 = new item)", fontsize=8)
    ax.set_ylabel("Weight on the ID embedding", fontsize=8)
    _save(fig, f"{dataset}-{protocol}-gate", rows)  # run may contain a folder


# The evaluation sets of a --holdout run: key in the run's history, label, color, marker.
CURVE_SERIES = (
    ("trained_on", "Training period, users trained on", CONTEXT, "D"),
    ("held_out", "Training period, users left out", BLUE, "o"),
    ("val", "Validation period", ORANGE, "s"),
)


def plot_curves(dataset, run):
    with open(RUNS_DIR / run / "metrics.json") as f:
        history = json.load(f)["history"]
    assert all(key in history[0] for key, _, _, _ in CURVE_SERIES), "the run needs --holdout"
    epochs = [h["epoch"] for h in history]
    panels = [("ndcg@10", "All targets")] + [(f"ndcg@10_{name}", f"{name.capitalize()} targets") for name, _, _ in BUCKETS]

    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.75))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.66, bottom=0.155, wspace=0.30)
    fig.text(0.012, 0.975, "NDCG@10 after each epoch: the training period against the two months after it",
             fontsize=9, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.915, f"{DATASET_NAMES[dataset]}, run {run}; epoch 0 is the untrained model, which ranks by text similarity",
             fontsize=7.5, color=INK_2, va="top")
    handles = [
        Line2D([], [], color=color, linewidth=2 * PX, marker=marker, markersize=8 * PX, markeredgecolor="white",
               markeredgewidth=0, label=label)
        for _, label, color, marker in CURVE_SERIES
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.875), ncols=3, frameon=False,
               fontsize=7.5, labelcolor=INK_2, handlelength=2.2, columnspacing=1.6)
    for ax, (metric, title) in zip(axes, panels):
        ax.set_title(title, loc="left", fontsize=8, color=INK, fontweight="bold", pad=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, labelsize=7)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        top = max(h[key][metric] for h in history for key, _, _, _ in CURVE_SERIES)
        ax.set_ylim(0, top * 1.12)
        ax.set_xlim(0, epochs[-1])
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        for key, _, color, marker in CURVE_SERIES:
            y = [h[key][metric] for h in history]
            ax.plot(epochs, y, color=color, linewidth=2 * PX, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.plot(epochs[-1], y[-1], marker=marker, markersize=10 * PX, markerfacecolor=color, markeredgecolor="white",
                    markeredgewidth=2 * PX, zorder=4, clip_on=False)
    axes[0].set_ylabel("NDCG@10", fontsize=8)
    fig.text(0.525, 0.02, "Epoch", fontsize=8, color=INK_2, ha="center")
    rows = [
        {"epoch": h["epoch"], "set": label, **{title: round(h[key][metric], 4) for metric, title in panels},
         "loss": round(h[key]["loss"], 4) if "loss" in h[key] else ""}
        for h in history
        for key, label, _, _ in CURVE_SERIES
    ]
    _save(fig, f"{dataset}-curves-{run.replace('/', '-')}", rows)


def plot_new_items(datasets=("beauty", "toys"), days=70, history_days=700):
    """Share of each window's interactions on items never seen before the window, over the
    history_days before the test period and the test period itself, with the validation and test
    periods shaded and labelled with the share of their targets on new items. Windows of `days`
    days are aligned to the start of the test period."""
    import datetime as dt

    import matplotlib.dates as mdates

    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5, 2.35), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.72, bottom=0.14, wspace=0.10)
    fig.text(0.012, 0.975, "Interactions on items new to the catalog, per 70-day window",
             fontsize=9, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.895, "Validation and test periods shaded, with the share of their targets on new items",
             fontsize=7.5, color=INK_2, va="top")
    rows = []
    to_date = lambda t: dt.datetime.fromtimestamp(int(t), dt.timezone.utc)
    for ax, dataset in zip(np.atleast_1d(axes), datasets):
        inter = data.load(dataset)
        selection, refit = data.make_split(inter, "chrono"), data.make_split(inter, "chrono", refit=True)
        span = days * data.DAY
        first = np.full(inter.num_items + 1, np.iinfo(np.int64).max)
        np.minimum.at(first, inter.item, inter.time)
        starts = np.arange(refit.train_end - history_days * data.DAY, inter.time.max(), span)
        share, xs = [], []
        for start in starts:
            inside = (inter.time >= start) & (inter.time < start + span)
            if inside.sum() < 1000:  # the end of the data
                continue
            share.append(100 * np.mean(first[inter.item[inside]] >= start))
            xs.append(to_date(start + span / 2))
            rows.append({"dataset": DATASET_NAMES[dataset], "window start": to_date(start).date().isoformat(),
                         "interactions": int(inside.sum()), "share on new items (%)": round(share[-1], 1)})
        _panel(ax, DATASET_NAMES[dataset])
        ax.spines[["bottom"]].set_visible(True)
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)
        for (lo, hi), name, split in (((selection.train_end, refit.train_end), "validation", selection),
                                      ((refit.train_end, inter.time.max()), "test", refit)):
            targets = np.concatenate((split.val if name == "validation" else split.test).targets)
            new = 100 * np.mean(split.counts[targets] == 0)
            ax.axvspan(to_date(lo), to_date(hi), color=GRID, alpha=0.55 if name == "validation" else 1.0, lw=0, zorder=0)
            ax.text(to_date((lo + hi) / 2), 0.97, f"{name}: {new:.0f}% new", transform=ax.get_xaxis_transform(),
                    fontsize=6.5, color=INK_2, ha="center", va="top", rotation=90)
        ax.plot(xs, share, color=BLUE, linewidth=2 * PX, marker="o", markersize=6 * PX, markeredgecolor="white",
                markeredgewidth=1 * PX, zorder=3)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.tick_params(axis="x", length=0, labelsize=6.5)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    np.atleast_1d(axes)[0].set_ylim(0, None)
    np.atleast_1d(axes)[0].set_ylabel("Interactions on new items", fontsize=7.5)
    _save(fig, "new-items-over-time", rows)


COUNT_RANGES = ((0, 0), (1, 5), (6, 20), (21, 50), (51, 100), (101, None))


def plot_count_ranges(dataset, protocol, part="test"):
    """NDCG@10 of the ID-only SASRec, the chosen fusion model and their mix by count, for targets
    grouped by how often their item was seen in training (finer than cold, tail and head), with the
    share of targets in each group under the axis."""
    regime = regime_of(dataset, protocol)
    runs = finished_runs(dataset, protocol)
    series = [(stem, color, marker) for stem, color, marker in line_series(regime)
              if stem in runs and stem != "text-knn-recent" and all((d / "ranks.npz").exists() for d in runs[stem])]
    names = [f"{lo}" if lo == hi else f"{lo}+" if hi is None else f"{lo}\u2013{hi}" for lo, hi in COUNT_RANGES]
    values, shares = {}, None
    for stem, _, _ in series:
        per_seed = []
        for d in runs[stem]:
            z = np.load(d / "ranks.npz")
            rank, count = z[f"{part}_rank"], z[f"{part}_count"]
            gain = np.where(rank <= 10, 1.0 / np.log2(1.0 + rank), 0.0)
            groups = [(count >= lo) & (count <= (hi if hi is not None else np.inf)) for lo, hi in COUNT_RANGES]
            per_seed.append([gain[g].mean() if g.any() else np.nan for g in groups])
            shares = [g.mean() for g in groups]
        values[stem] = np.mean(per_seed, axis=0)  # every seed has the same targets, so an empty range is empty in all

    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.70, bottom=0.25)
    fig.text(0.012, 0.975, "NDCG@10 by how often the target item was seen in training",
             fontsize=9, fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.905, _subtitle(dataset, protocol, part, runs, regime), fontsize=7.5, color=INK_2, va="top")
    _panel(ax, "")
    ax.spines[["bottom"]].set_visible(True)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    x = np.arange(len(COUNT_RANGES))
    for stem, color, marker in series:
        ax.plot(x, values[stem], color=color, linewidth=2 * PX, marker=marker, markersize=8 * PX, markeredgecolor="white",
                markeredgewidth=1 * PX, zorder=3, label=describe(stem, regime)[1])
    ax.set_xticks(x, [f"{n}\n{100 * sh:.0f}% of targets" for n, sh in zip(names, shares)], fontsize=6.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Training interactions of the target item", fontsize=7.5)
    ax.set_ylabel("NDCG@10", fontsize=7.5)
    ax.set_ylim(0, None)
    fig.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), ncols=3, frameon=False, fontsize=7, labelcolor=INK_2,
               handlelength=2.0, columnspacing=1.4)
    rows = [{"model": describe(stem, regime)[1], **{n: round(float(v), 4) for n, v in zip(names, values[stem])}}
            for stem, _, _ in series]
    rows.append({"model": "share of targets", **{n: round(float(sh), 4) for n, sh in zip(names, shares)}})
    _save(fig, f"{dataset}-{protocol}-count-ranges-{part}", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="beauty", choices=sorted(data.DATASETS))
    p.add_argument("--protocol", default="chrono", choices=("chrono", "loo"))
    p.add_argument("--part", default="test", choices=("val", "test"))
    p.add_argument("--gate-run", default=None, help="a gate tower run, relative to runs/, to draw the gate figure for")
    p.add_argument("--curves-run", default=None, help="a run trained with --holdout, relative to runs/, to draw the curves for")
    p.add_argument("--new-items", action="store_true", help="draw the share of interactions on new items over time instead")
    args = p.parse_args()
    if args.new_items:
        plot_new_items()
    elif args.curves_run:
        plot_curves(args.dataset, args.curves_run)
    else:
        plot_buckets(args.dataset, args.protocol, args.part)
        plot_ranks(args.dataset, args.protocol, args.part)
        plot_count_ranges(args.dataset, args.protocol, args.part)
        if args.gate_run:
            plot_gate(args.dataset, args.protocol, args.gate_run)
