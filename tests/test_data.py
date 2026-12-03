import numpy as np
import pytest

from coldrec import data
from coldrec.data import (DAY, Interactions, chrono_cutoffs, chrono_split, loo_split, pad_histories, pad_targets,
                          replay_states, training_arrays)


def make(rows):
    """Interactions from (user, item, day) triples."""
    rows = sorted(rows, key=lambda r: r[2])
    user, item, day = (np.array(x) for x in zip(*rows))
    return Interactions("toy", user, item, day * DAY, int(user.max()) + 1, int(item.max()))


def random_interactions(seed=0, users=60, items=40):
    """Bursty toy data: each user reviews several items on each of a few days."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(users):
        chosen = rng.permutation(items)[: rng.integers(2, 12)] + 1
        days = np.sort(rng.integers(0, 100, size=rng.integers(1, 5)))
        rows += [(u, int(i), int(rng.choice(days))) for i in chosen]
    return make(rows)


def test_chrono_split_small_example():
    inter = make(
        [(0, 1, 0), (0, 2, 1), (0, 3, 7), (0, 4, 7), (0, 5, 9), (1, 2, 2), (1, 1, 3), (1, 6, 8), (2, 7, 8), (2, 3, 9)]
    )
    assert chrono_cutoffs(inter.time) == (8 * DAY, 9 * DAY)  # train: days 0-7, val: day 8, test: day 9
    split = chrono_split(inter)

    assert split.counts.tolist() == [0, 2, 2, 1, 1, 0, 0, 0]
    assert split.train_users.tolist() == [0, 1]
    assert [s.tolist() for s in split.train_seqs] == [[1, 2, 3, 4], [2, 1]]
    # User 2's first interaction (item 7, day 8) has no earlier day to predict from.
    assert split.val.users.tolist() == [1]
    assert [h.tolist() for h in split.val.history] == [[2, 1]]
    assert [t.tolist() for t in split.val.targets] == [[6]]
    assert split.test.users.tolist() == [0, 2]
    assert [h.tolist() for h in split.test.history] == [[1, 2, 3, 4], [7]]
    assert [t.tolist() for t in split.test.targets] == [[5], [3]]
    assert split.test.times.tolist() == [9 * DAY, 9 * DAY]
    # The training period as examples: user 0 on days 1 and 7, user 1 on day 3.
    assert split.train_end == 8 * DAY and split.train.users.tolist() == [0, 0, 1]
    assert [h.tolist() for h in split.train.history] == [[1], [1, 2], [2]]
    assert [t.tolist() for t in split.train.targets] == [[2], [3, 4], [1]]
    assert pad_targets(split.train.targets).tolist() == [[2, 0], [3, 4], [1, 0]]

    # Replayed in 4-day windows: days 4-7 (index 0) and days 0-3 (index 1).
    window, counts, available = replay_states(inter, split, window_days=4)
    assert window.tolist() == [1, 0, 1]
    assert counts.tolist() == [[0, 2, 2, 0, 0, 0, 0, 0], [0] * 8]  # items 3 and 4 are new in days 4-7
    assert available.tolist() == [[False, True, True, True, True, False, False, False],
                                  [False, True, True, False, False, False, False, False]]


def test_chrono_split_never_uses_same_day_or_future_items():
    inter = random_interactions()
    t1, t2 = chrono_cutoffs(inter.time)
    when = {(u, i): t for u, i, t in zip(inter.user, inter.item, inter.time)}
    first = {}
    for u, t in zip(inter.user, inter.time):
        first[u] = min(first.get(u, t), t)
    split = chrono_split(inter)

    assert split.counts.sum() == (inter.time < t1).sum()
    seen_targets = set()
    for part, lo, hi in ((split.train, -np.inf, t1), (split.val, t1, t2), (split.test, t2, np.inf)):
        assert len(part.users) > 0
        for u, hist, targets, time in zip(part.users, part.history, part.targets, part.times):
            target_times = {when[u, i] for i in targets}
            assert target_times == {time}  # one example per user and day
            (t,) = target_times
            assert lo <= t < hi
            hist_times = [when[u, i] for i in hist]
            assert len(hist) > 0 and max(hist_times) < t
            assert hist_times == sorted(hist_times)
            seen_targets |= {(u, i) for i in targets}
    # Every interaction with an earlier day of history is a target exactly once.
    expected = {(u, i) for (u, i), t in when.items() if t > first[u]}
    assert seen_targets == expected
    assert sum(len(t) for p in (split.train, split.val, split.test) for t in p.targets) == len(expected)

    # In a replayed window every target and history item is in the catalog, with only earlier interactions counted.
    window, counts, available = replay_states(inter, split, window_days=10)
    first_seen = {}
    for (u, i), t in when.items():
        first_seen[i] = min(first_seen.get(i, t), t)
    for w, hist, targets, time in zip(window, split.train.history, split.train.targets, split.train.times):
        assert available[w][targets].all() and available[w][hist].all()
        start = split.train_end - ((split.train_end - 1 - time) // (10 * DAY) + 1) * 10 * DAY
        for i in targets:
            assert counts[w][i] == sum(1 for (_, j), t in when.items() if j == i and t < start)
            assert (counts[w][i] == 0) == (first_seen[i] >= start)
    assert not available[:, 0].any() and (counts.sum(1) <= split.counts.sum()).all()


def test_replay_lag_counts_what_was_known_that_long_before_each_window():
    inter = random_interactions()
    split = chrono_split(inter)
    window, counts, available = replay_states(inter, split, window_days=10)
    lagged_window, lagged, lagged_available = replay_states(inter, split, window_days=10, lag_days=5)
    assert (window == lagged_window).all() and (available == lagged_available).all()
    for row in range(len(counts)):
        start = split.train_end - (np.unique(window)[row] + 1) * 10 * DAY
        expected = np.bincount(inter.item[inter.time < start - 5 * DAY], minlength=inter.num_items + 1)
        assert (lagged[row] == expected).all() and (lagged[row] <= counts[row]).all()
    assert (lagged < counts).any()  # some items had interactions in the five days before a window


def test_refit_split_moves_the_validation_period_into_training():
    inter = random_interactions()
    _, t2 = chrono_cutoffs(inter.time)
    split, refit = chrono_split(inter), chrono_split(inter, refit=True)

    assert refit.train_end == t2 and len(refit.val.history) == 0
    assert refit.counts.sum() == (inter.time < t2).sum()
    # The test examples are the same; the validation examples have become training examples.
    assert refit.test.users.tolist() == split.test.users.tolist()
    for a, b in zip(refit.test.history + refit.test.targets, split.test.history + split.test.targets):
        assert a.tolist() == b.tolist()
    assert len(refit.train.history) == len(split.train.history) + len(split.val.history)
    assert refit.train.times.max() < t2 <= refit.test.times.min()
    # Replay windows then end at the start of the test period.
    window, counts, _ = replay_states(inter, refit, window_days=10)
    assert (counts[0] == np.bincount(inter.item[inter.time < t2 - 10 * DAY], minlength=inter.num_items + 1)).all()
    assert data.make_split(inter, "chrono", refit=True).train_end == t2
    with pytest.raises(AssertionError):
        data.make_split(inter, "loo", refit=True)


def test_gap_split_validates_as_far_behind_training_as_the_test_period():
    inter = random_interactions()
    t1, t2 = chrono_cutoffs(inter.time)
    split, gap = chrono_split(inter), chrono_split(inter, gap=True)

    assert gap.train_end == t1 - (t2 - t1) and gap.counts.sum() == (inter.time < gap.train_end).sum()
    # Validation is the same set of examples, with the same histories; nothing in between is a target.
    assert gap.val.users.tolist() == split.val.users.tolist() and len(gap.val.history) > 0
    for a, b in zip(gap.val.history + gap.val.targets, split.val.history + split.val.targets):
        assert a.tolist() == b.tolist()
    assert gap.train.times.max() < gap.train_end and len(gap.train.history) < len(split.train.history)
    assert len(gap.test.history) == 0
    assert all(len(s) == np.searchsorted(np.sort(inter.time[inter.user == u]), gap.train_end)
               for u, s in zip(gap.train_users, gap.train_seqs))
    # More validation targets are new to the model than in the normal split.
    new = lambda s: sum(int((s.counts[t] == 0).sum()) for t in s.val.targets)
    assert new(gap) >= new(split)
    with pytest.raises(AssertionError):
        chrono_split(inter, refit=True, gap=True)


def test_loo_split():
    inter = make([(0, 1, 0), (0, 2, 1), (0, 3, 2), (0, 4, 3), (1, 5, 0), (1, 1, 1), (2, 2, 5), (2, 3, 6), (2, 1, 7)])
    split = loo_split(inter)
    assert split.train_users.tolist() == [0, 2]  # user 1 has fewer than 3 items
    assert [s.tolist() for s in split.train_seqs] == [[1, 2], [2]]
    assert split.counts.tolist() == [0, 1, 2, 0, 0, 0]
    assert [t.tolist() for t in split.val.targets] == [[3], [3]]
    assert [h.tolist() for h in split.test.history] == [[1, 2, 3], [2, 3]]
    assert [t.tolist() for t in split.test.targets] == [[4], [1]]


def test_padding_helpers():
    hist, lengths = pad_histories([np.array([1, 2, 3, 4]), np.array([5])], max_len=3)
    assert hist.tolist() == [[2, 3, 4], [5, 0, 0]] and lengths.tolist() == [3, 1]
    keep = np.array([False, True, False, True, True, False])
    hist, lengths = pad_histories([np.array([1, 2, 3, 4]), np.array([5])], max_len=3, keep=keep)
    assert hist.tolist() == [[1, 3, 4], [0, 0, 0]] and lengths.tolist() == [3, 0]

    inp, tgt = training_arrays([np.array([1, 2, 3, 4, 5]), np.array([9]), np.array([6, 7])], max_len=3)
    assert inp.tolist() == [[2, 3, 4], [6, 0, 0]]
    assert tgt.tolist() == [[3, 4, 5], [7, 0, 0]]


# (users, items, interactions), new items, share of test interactions on new items under the
# chronological split and under leave-one-out: the rows of Table 1 in the proposal.
TABLE_1 = {
    "beauty": ((22363, 12101, 198502), 326, 0.269, 0.006),
    "toys": ((19412, 11924, 167597), 288, 0.186, 0.014),
    "ml-1m": ((6040, 3706, 1000209), 44, 0.001, 0.0003),
}


@pytest.mark.parametrize("name", sorted(TABLE_1))
def test_real_data_matches_proposal_table(name):
    if not (data.DATA_DIR / "processed" / name / "interactions.npz").exists():
        pytest.skip(f"{name} is not prepared")
    size, new_items, chrono_cold, loo_cold = TABLE_1[name]
    inter = data.load(name)
    assert (inter.num_users, inter.num_items, len(inter.item)) == size
    _, t2 = chrono_cutoffs(inter.time)
    split = chrono_split(inter)
    assert (split.counts[1:] == 0).sum() == new_items
    assert abs((split.counts[inter.item[inter.time >= t2]] == 0).mean() - chrono_cold) < 0.001
    loo = loo_split(inter)
    assert abs(np.mean([loo.counts[t[0]] == 0 for t in loo.test.targets]) - loo_cold) < 0.001
