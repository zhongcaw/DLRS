"""Datasets, splits, and evaluation examples.

Items are indexed 1..num_items (0 is padding); users are 0..num_users-1.

Two protocols:
  chrono  Train on interactions before the 80th-percentile timestamp, validate on the next
          10%, test on the last 10%. A target is predicted only from the user's
          interactions in strictly earlier time units (days for Amazon, whose timestamps
          are dates, so the order within a day is unknown; seconds for MovieLens).
  loo     Leave-one-out (last item = test, second-to-last = validation): the standard
          SASRec protocol, kept to check the implementation against published numbers.
"""

import ast
import gzip
import html
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_SNAP = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles"
DATASETS = {
    "beauty": {"reviews": f"{_SNAP}/reviews_Beauty_5.json.gz", "meta": f"{_SNAP}/meta_Beauty.json.gz"},
    "toys": {
        "reviews": f"{_SNAP}/reviews_Toys_and_Games_5.json.gz",
        "meta": f"{_SNAP}/meta_Toys_and_Games.json.gz",
    },
    "ml-1m": {"zip": "https://files.grouplens.org/datasets/movielens/ml-1m.zip"},
}
DAY = 86400
# Resolution of the timestamps in seconds: Amazon review times are dates (midnight UTC),
# MovieLens rating times are exact. Interactions of a user within one unit have no known order.
TIME_UNIT = {"beauty": DAY, "toys": DAY, "ml-1m": 1}


@dataclass
class Interactions:
    """All interactions of a dataset; rows are sorted by time (file order breaks ties)."""

    name: str
    user: np.ndarray
    item: np.ndarray
    time: np.ndarray
    num_users: int
    num_items: int
    time_unit: int = DAY


@dataclass
class EvalSet:
    users: np.ndarray  # [M] user of each example
    history: list  # [M] arrays: every earlier item of the user, oldest first
    targets: list  # [M] arrays: the items to predict
    times: np.ndarray = None  # [M] timestamp of the targets


@dataclass
class Split:
    train_users: np.ndarray  # user of each training sequence
    train_seqs: list  # one array per user with training interactions, oldest first
    counts: np.ndarray  # [num_items + 1] number of training interactions per item
    val: EvalSet
    test: EvalSet
    # chrono only: the training period as examples of the same form as val and test, and its end
    train: EvalSet = None
    train_end: int = None


# --------------------------------------------------------------------------------------
# Download and parsing
# --------------------------------------------------------------------------------------


def raw_path(name: str, part: str) -> Path:
    return DATA_DIR / "raw" / name / DATASETS[name][part].rsplit("/", 1)[1]


def download(name: str) -> None:
    for part, url in DATASETS[name].items():
        path = raw_path(name, part)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)


def item_text(meta: dict) -> str:
    """One string per item: title, brand, category path, description."""
    cats = meta.get("categories") or []
    path = " > ".join(cats[0]) if cats and isinstance(cats[0], list) else ""
    parts = [meta.get("title"), meta.get("brand"), path, meta.get("description")]
    return ". ".join(html.unescape(str(p)).strip() for p in parts if p)


def _read_amazon(name: str):
    """(users, items, times, {item: text}) from the 5-core reviews and the product metadata."""
    users, asins, times = [], [], []
    with gzip.open(raw_path(name, "reviews"), "rt") as f:
        for line in f:
            r = json.loads(line)
            users.append(r["reviewerID"])
            asins.append(r["asin"])
            times.append(int(r["unixReviewTime"]))
    # The 2014 metadata lines are Python literals, not JSON.
    wanted, texts = set(asins), {}
    with gzip.open(raw_path(name, "meta"), "rt") as f:
        for line in f:
            if line.startswith("{'asin': '") and line[10:20] not in wanted:
                continue
            m = ast.literal_eval(line)
            if m.get("asin") in wanted:
                texts[m["asin"]] = item_text(m)
    return users, asins, times, texts


def _read_movielens(name: str):
    """(users, items, times, {item: text}); every rating counts as an interaction."""
    with zipfile.ZipFile(raw_path(name, "zip")) as z:
        ratings = [line.split("::") for line in z.read(f"{name}/ratings.dat").decode().splitlines()]
        movies = [line.split("::") for line in z.read(f"{name}/movies.dat").decode("latin-1").splitlines()]
    users, items, _, times = ([int(x) for x in column] for column in zip(*ratings))
    texts = {int(movie): f"{title}. {genres.replace('|', ', ')}" for movie, title, genres in movies}
    return users, items, times, texts


def prepare(name: str) -> Path:
    """Parse the raw files into data/processed/<name>/{interactions.npz, items.json}."""
    out = DATA_DIR / "processed" / name
    if (out / "interactions.npz").exists() and (out / "items.json").exists():
        return out
    download(name)
    users, items, times, texts = (_read_movielens if "zip" in DATASETS[name] else _read_amazon)(name)
    _, user = np.unique(users, return_inverse=True)
    item_ids, item = np.unique(items, return_inverse=True)
    time = np.asarray(times, dtype=np.int64)
    order = np.argsort(time, kind="stable")

    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "interactions.npz", user=user[order], item=item[order] + 1, time=time[order])
    with open(out / "items.json", "w") as f:
        json.dump({"id": item_ids.tolist(), "text": [texts.get(i, "") for i in item_ids.tolist()]}, f)
    return out


def load(name: str) -> Interactions:
    z = np.load(prepare(name) / "interactions.npz")
    user, item, time = z["user"], z["item"], z["time"]
    return Interactions(name, user, item, time, int(user.max()) + 1, int(item.max()), TIME_UNIT[name])


def load_item_texts(name: str) -> list:
    """Texts of items 1..num_items, in item-index order."""
    with open(prepare(name) / "items.json") as f:
        return json.load(f)["text"]


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------


def _per_user(inter: Interactions):
    """Yield (user, items, times) with each user's interactions oldest first."""
    order = np.argsort(inter.user, kind="stable")  # rows are already time-sorted
    bounds = np.flatnonzero(np.diff(inter.user[order])) + 1
    for rows in np.split(order, bounds):
        yield int(inter.user[rows[0]]), inter.item[rows], inter.time[rows]


def chrono_cutoffs(time: np.ndarray, train_frac: float = 0.8, val_frac: float = 0.1):
    """Timestamps t1, t2: train is time < t1, validation t1 <= time < t2, test time >= t2."""
    t1 = np.quantile(time, train_frac, method="lower")
    t2 = np.quantile(time, train_frac + val_frac, method="lower")
    return int(t1), int(t2)


def chrono_split(inter: Interactions, train_frac: float = 0.8, val_frac: float = 0.1, refit: bool = False,
                 gap: bool = False) -> Split:
    """refit moves the training cutoff to the start of the test period: the validation period
    becomes training data, the validation set is empty and the test set is unchanged.

    gap moves the training cutoff back by the length of the validation period instead. The
    stretch in between is neither trained on nor evaluated, it only appears in the histories,
    so the validation set, unchanged, lies as far behind the training data as the test set does
    in the normal split. The test set is left empty: it would lie twice as far behind.
    """
    assert not (refit and gap), "refit and gap move the training cutoff in opposite directions"
    t1, t2 = chrono_cutoffs(inter.time, train_frac, val_frac)
    val_start = t1
    if refit:
        t1 = val_start = t2
    if gap:
        t1 = t1 - (t2 - t1)
    counts = np.bincount(inter.item[inter.time < t1], minlength=inter.num_items + 1)
    train_users, train_seqs = [], []
    train, val, test = (EvalSet([], [], [], []) for _ in range(3))
    for user, items, times in _per_user(inter):
        n_train = int(np.searchsorted(times, t1))
        if n_train >= 1:
            train_users.append(user)
            train_seqs.append(items[:n_train])
        unit = times // inter.time_unit
        starts = np.flatnonzero(np.diff(unit, prepend=unit[0] - 1))  # first row of each time unit
        for start, end in zip(starts[1:], np.append(starts[2:], len(items))):  # the first has no history
            if (gap and times[start] >= t2) or t1 <= times[start] < val_start:
                continue  # with a gap: the test period, and the stretch between training and validation
            target_set = train if times[start] < t1 else val if times[start] < t2 else test
            target_set.users.append(user)
            target_set.history.append(items[:start])
            target_set.targets.append(items[start:end])
            target_set.times.append(times[start])
    for s in (train, val, test):
        s.users, s.times = np.asarray(s.users), np.asarray(s.times)
    return Split(np.asarray(train_users), train_seqs, counts, val, test, train, t1)


def replay_states(inter: Interactions, split: Split, window_days: int, lag_days: int = 0):
    """Item states of the past, for training that replays how items entered the catalog.

    The training period is cut into windows of window_days that end at the training cutoff.
    While a window is replayed the model sees the catalog as it stood then: an item counts
    only its interactions before the window started (an item first seen inside the window
    is new), and an item first seen after the window is not a candidate yet. With lag_days,
    the counts are those of lag_days before the window started, as a model last updated then
    would know them; which items are candidates does not change.

    Returns (window of each training example [M], counts [W, num_items + 1],
    available [W, num_items + 1]); only windows that contain examples are kept.
    """
    span = window_days * DAY
    window, index = np.unique((split.train_end - 1 - split.train.times) // span, return_inverse=True)
    in_train = inter.time < split.train_end
    items, times = inter.item[in_train], inter.time[in_train]
    first_seen = np.full(inter.num_items + 1, np.iinfo(np.int64).max)
    np.minimum.at(first_seen, items, times)
    counts = np.zeros((len(window), inter.num_items + 1), dtype=np.int64)
    available = np.zeros((len(window), inter.num_items + 1), dtype=bool)
    for row, w in enumerate(window):
        start = split.train_end - (w + 1) * span
        counts[row] = np.bincount(items[times < start - lag_days * DAY], minlength=inter.num_items + 1)
        available[row] = first_seen < start + span
    return index, counts, available


def loo_split(inter: Interactions) -> Split:
    counts = np.zeros(inter.num_items + 1, dtype=np.int64)
    train_users, train_seqs = [], []
    val, test = EvalSet([], [], [], []), EvalSet([], [], [], [])
    for user, items, times in _per_user(inter):
        if len(items) < 3:
            continue
        train_users.append(user)
        train_seqs.append(items[:-2])
        np.add.at(counts, items[:-2], 1)
        for s, pos in ((val, len(items) - 2), (test, len(items) - 1)):
            s.users.append(user)
            s.history.append(items[:pos])
            s.targets.append(items[pos : pos + 1])
            s.times.append(times[pos])
    for s in (val, test):
        s.users, s.times = np.asarray(s.users), np.asarray(s.times)
    return Split(np.asarray(train_users), train_seqs, counts, val, test)


def make_split(inter: Interactions, protocol: str, refit: bool = False, gap: bool = False) -> Split:
    if protocol == "chrono":
        return chrono_split(inter, refit=refit, gap=gap)
    assert not refit and not gap, "refit and gap are defined for the chrono protocol"
    return loo_split(inter)


# --------------------------------------------------------------------------------------
# Padding
# --------------------------------------------------------------------------------------


def pad_histories(histories: list, max_len: int, keep: np.ndarray = None):
    """Right-pad the most recent max_len items of each history; returns (matrix, lengths).

    keep, if given, is a boolean mask over item ids: other items are dropped first.
    """
    out = np.zeros((len(histories), max_len), dtype=np.int64)
    lengths = np.zeros(len(histories), dtype=np.int64)
    for row, h in enumerate(histories):
        if keep is not None:
            h = h[keep[h]]
        h = h[-max_len:]
        out[row, : len(h)] = h
        lengths[row] = len(h)
    return out, lengths


def pad_targets(targets: list):
    """[M, most targets of any example] matrix of the targets, zero-padded."""
    out = np.zeros((len(targets), max(len(t) for t in targets)), dtype=np.int64)
    for row, t in enumerate(targets):
        out[row, : len(t)] = t
    return out


def training_arrays(train_seqs: list, max_len: int):
    """Next-item inputs and targets, right-padded to max_len: one row per user with >= 2 items."""
    train_seqs = [s for s in train_seqs if len(s) >= 2]
    inp = np.zeros((len(train_seqs), max_len), dtype=np.int64)
    tgt = np.zeros_like(inp)
    for row, s in enumerate(train_seqs):
        s = s[-(max_len + 1) :]
        inp[row, : len(s) - 1] = s[:-1]
        tgt[row, : len(s) - 1] = s[1:]
    return inp, tgt
