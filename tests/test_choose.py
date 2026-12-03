import json

import pytest

from coldrec import choose


def metrics(scores, select="ndcg@10", factors=None):
    """A finished run: scores[epoch - 1] is {factor: validation score}, or one score without a factor grid."""
    history = [{"epoch": 0, "val": {select: 0.0}}]  # the untrained model of a --holdout run is no candidate
    for epoch, by_factor in enumerate(scores, start=1):
        if isinstance(by_factor, dict):
            history.append({"epoch": epoch, "val": {select: max(by_factor.values())},
                            "val_by_shrink": {f"{f:g}": v for f, v in by_factor.items()}})
        else:
            history.append({"epoch": epoch, "val": {select: by_factor}})
    return {"config": {"select": select, "shrink": factors or [1.0]}, "history": history}


def test_pair_scores_reads_every_epoch_and_factor():
    pairs = choose.pair_scores(metrics([{1: 0.2, 0.5: 0.3}, {1: 0.1, 0.5: 0.4}]))
    assert pairs == {(1, 1.0): 0.2, (1, 0.5): 0.3, (2, 1.0): 0.1, (2, 0.5): 0.4}
    # Without a grid of factors, the run's single factor is the one its validation score belongs to.
    assert choose.pair_scores(metrics([0.2, 0.3], factors=[0.5])) == {(1, 0.5): 0.2, (2, 0.5): 0.3}
    with pytest.raises(AssertionError):
        choose.pair_scores(metrics([0.2], select="last"))


def test_choose_takes_the_best_mean_over_the_runs():
    runs = [choose.pair_scores(metrics([{1: 0.20, 0.5: 0.30}, {1: 0.10, 0.5: 0.41}])),
            choose.pair_scores(metrics([{1: 0.22, 0.5: 0.31}, {1: 0.12, 0.5: 0.40}, {1: 0.9, 0.5: 0.9}]))]
    best, stats = choose.choose(runs)
    assert best == (2, 0.5)  # epoch 3 exists in one run only
    assert set(stats) == {(1, 1.0), (1, 0.5), (2, 1.0), (2, 0.5)}
    assert stats[2, 0.5][0] == pytest.approx(0.405) and stats[2, 0.5][1] == pytest.approx(0.005)
    # A single run has no standard error: the plain best pair.
    assert choose.choose(runs[:1])[0] == (2, 0.5)


def test_choose_prefers_no_shrinking_when_validation_cannot_tell():
    tie = [choose.pair_scores(metrics([{1: 0.300, 0.5: 0.310}])), choose.pair_scores(metrics([{1: 0.304, 0.5: 0.296}]))]
    assert choose.choose(tie)[0] == (1, 1.0)  # 0.303 against 0.302 with a standard error of 0.007
    clear = [choose.pair_scores(metrics([{1: 0.300, 0.5: 0.330}])), choose.pair_scores(metrics([{1: 0.304, 0.5: 0.332}]))]
    assert choose.choose(clear)[0] == (1, 0.5)


def test_command_line_reads_the_seeds_of_one_setting(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(choose, "RUNS_DIR", tmp_path)
    for name, scores in (("gap/toy-fusion-s0", [{1: 0.2, 0.5: 0.3}]), ("gap/toy-fusion-s1", [{1: 0.2, 0.5: 0.3}]),
                         ("gap/toy-fusion-small-s0", [{1: 0.9, 0.5: 0.1}])):  # another setting, not a seed
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "metrics.json").write_text(json.dumps(metrics(scores)))
    choose.main(["gap/toy-fusion"])
    out = capsys.readouterr()
    assert out.out.strip() == "--epochs 1 --shrink 0.5" and "over 2 run(s)" in out.err


def test_choose_candidate_takes_the_first_that_validation_cannot_tell_from_the_best():
    assert choose.choose_candidate([(0.30, 0.01), (0.33, 0.01), (0.32, 0.02)]) == 1
    assert choose.choose_candidate([(0.30, 0.01), (0.325, 0.01), (0.33, 0.01)]) == 1  # the second is within one standard error
    assert choose.choose_candidate([(0.30, 0.01), (0.305, 0.01)]) == 0
    assert choose.choose_candidate([(0.31, 0.0), (0.30, 0.0)]) == 0
    assert choose.choose_candidate([(0.30, 0.0), (0.31, 0.0)]) == 1  # one run each: the plain best


def test_command_line_picks_a_candidate_and_prints_its_options_first(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(choose, "RUNS_DIR", tmp_path)
    settings = {"gap/toy-decay1": [{1: 0.20, 0.5: 0.21}], "gap/toy-decay0.7": [{1: 0.30, 0.5: 0.35}], "gap/toy-decay0.5": [{1: 0.33, 0.5: 0.31}]}
    for name, scores in settings.items():
        for seed in (0, 1):
            (tmp_path / f"{name}-s{seed}").mkdir(parents=True)
            (tmp_path / f"{name}-s{seed}" / "metrics.json").write_text(json.dumps(metrics(scores)))
    choose.main([f"{name}=--text-decay {name.split('decay')[1]}" for name in settings])
    out = capsys.readouterr()
    assert out.out.strip() == "--text-decay 0.7 --epochs 1 --shrink 0.5"
    assert "gap/toy-decay0.5: epoch 1, factor 1: 0.3300" in out.err and "chosen: --text-decay 0.7" in out.err
