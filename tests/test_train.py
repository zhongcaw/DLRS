from types import SimpleNamespace

import numpy as np
import torch

from coldrec import train
from coldrec.baselines import text_knn_fn
from coldrec.data import DAY, Interactions, chrono_split
from coldrec.evaluate import rank_targets, summarize
from coldrec.model import ItemTower, SASRec


def toy(seed=0, users=60, items=40, rows=1500, days=500):
    """Random interactions, their time split, and a small sum-tower model with the text path."""
    rng = np.random.default_rng(seed)
    time = np.sort(rng.integers(0, days * DAY, rows))
    # Later items enter the catalog later, so that every replay window has new items.
    item = 1 + (rng.random(rows) * (5 + (items - 5) * time / time.max())).astype(np.int64)
    inter = Interactions("toy", rng.integers(0, users, rows), item, time, users, items)
    split = chrono_split(inter)
    text_emb = np.zeros((items + 1, 8), dtype=np.float32)
    text_emb[1:] = rng.normal(size=(items, 8))
    text_emb[1:] /= np.linalg.norm(text_emb[1:], axis=1, keepdims=True)
    torch.manual_seed(seed)
    model = SASRec(ItemTower("sum", split.counts, 16, text_emb), 16, max_len=10, dropout=0.0, text_skip=True)
    return inter, split, model


def options(**changed):
    base = dict(max_len=10, replay_days=70, replay_lag=0, replay=1.0, batch_size=32, holdout=0.0, seed=0, time_order=False)
    return SimpleNamespace(**{**base, **changed})


def test_held_out_examples_are_whole_users():
    inter, split, _ = toy()
    held = train.held_out_examples(inter, split, 0.3, seed=0)
    users = split.train.users
    assert 0 < held.sum() < len(held)
    assert not set(users[held]) & set(users[~held])
    assert not train.held_out_examples(inter, split, 0.0, seed=0).any()
    assert (held == train.held_out_examples(inter, split, 0.3, seed=0)).all()


def test_holdout_keeps_those_users_out_of_training(monkeypatch):
    inter, split, model = toy()
    held = train.held_out_examples(inter, split, 0.3, seed=0)
    histories = {tuple(h[-10:]) for h, out in zip(split.train.history, held) if not out}
    seen = []
    loss = model.next_day_loss

    def spy(hist, lengths, *args, **kwargs):
        seen.append((hist, lengths))
        return loss(hist, lengths, *args, **kwargs)

    monkeypatch.setattr(model, "next_day_loss", spy)
    epoch, check = train.next_day_losses(model, inter, split, options(holdout=0.3), "cpu")
    assert not seen and check is not None
    for _ in epoch():
        pass
    trained = [tuple(row[:n].tolist()) for hist, lengths in seen for row, n in zip(hist, lengths)]
    assert len(trained) == (~held).sum()
    assert set(trained) <= histories


def test_period_check_scores_each_example_against_its_window():
    inter, split, model = toy()
    epoch, check = train.next_day_losses(model, inter, split, options(holdout=0.3), "cpu")
    before = check()
    held = train.held_out_examples(inter, split, 0.3, seed=0)
    n_held = sum(len(t) for t, out in zip(split.train.targets, held) if out)
    assert before["held_out"]["n"] == n_held
    # The comparison sample has as many examples; items first seen in a window count as cold there.
    assert before["held_out"]["n_cold"] > 0 and before["trained_on"]["n_cold"] > 0
    assert np.isfinite(before["held_out"]["loss"]) and np.isfinite(before["trained_on"]["loss"])
    assert "ndcg@10_cold_per_item" not in before["held_out"]

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(30):
        model.train()
        for loss in epoch():
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    after = check()
    # Fitting the trained-on users helps them more than the users left out.
    assert after["trained_on"]["loss"] < before["trained_on"]["loss"]
    assert after["trained_on"]["loss"] - before["trained_on"]["loss"] < after["held_out"]["loss"] - before["held_out"]["loss"]
    assert not model.training  # measured without dropout


def test_without_holdout_there_is_no_check_and_every_example_is_trained():
    inter, split, model = toy()
    epoch, check = train.next_day_losses(model, inter, split, options(), "cpu")
    assert check is None
    assert len(list(epoch())) >= len(split.train.history) / 32


def test_weight_decay_groups():
    _, _, model = toy()
    groups = train.optimizer_groups(model, weight_decay=0.3, id_weight_decay=0.7)
    rate = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    named = dict(model.named_parameters())
    assert len(rate) == len(named)  # every parameter, once
    assert rate[id(named["tower.id_emb.weight"])] == 0.7
    assert rate[id(named["tower.count_emb.weight"])] == 0.3
    assert rate[id(named["tower.adapter.0.weight"])] == 0.3
    for name in ("text_scale", "tower.mask_emb", "tower.adapter.0.bias", "encoder.norm.weight"):
        assert rate[id(named[name])] == 0.0, name
    # A model without ID embeddings has no such group, and frozen parameters are left out.
    named["tower.id_emb.weight"].requires_grad_(False)
    assert all(g["weight_decay"] != 0.7 for g in train.optimizer_groups(model, 0.3, 0.7))


def test_describe_prints_the_held_out_lines_only_when_present():
    m = {"ndcg@10": 0.1, "ndcg@10_cold": 0.2, "ndcg@10_tail": 0.3, "ndcg@10_head": 0.4, "loss": 5.0}
    plain = train.describe({"epoch": 2, "loss": 7.5, "val": m, "seconds": 12.3})
    assert plain == "epoch   2  loss 7.5000  val ndcg@10 0.1000  cold 0.2000  tail 0.3000  head 0.4000  [12s]"
    both = train.describe({"epoch": 0, "val": m, "held_out": m, "trained_on": m, "seconds": 1.0})
    assert both.count("\n") == 2 and "held-out users" in both and "loss 5.0000" in both


def toy_args(*changed):
    """The recipe's options, small and for two epochs, as the run "toy"."""
    recipe = "--objective next-day --tower sum --text-skip --id-dropout 0.2 --ema 0.9 --replay-days 70 --select ndcg@10_macro"
    small = "--dim 16 --max-len 10 --batch-size 32 --device cpu --epochs 2 --run-name toy"
    return train.parse_args([*recipe.split(), *small.split(), *changed])


def run_toy(tmp_path, monkeypatch, *changed):
    """train.run() on the toy data with toy_args."""
    inter, _, model = toy()
    monkeypatch.setattr(train.data, "load", lambda name: inter)
    monkeypatch.setattr(train.text, "item_embeddings", lambda name, encoder=None: model.tower.text_emb.numpy())
    monkeypatch.setattr(train, "RUNS_DIR", tmp_path)
    return train.run(toy_args(*changed)), inter


def test_run_writes_results_and_history(tmp_path, monkeypatch):
    results, _ = run_toy(tmp_path, monkeypatch)
    assert results["best_epoch"] in (1, 2) and results["shrink"] == 1.0
    assert [h["epoch"] for h in results["history"]] == [1, 2]
    assert results["history"][0]["val"]["n"] == results["val"]["n"] > 0 and results["test"]["n"] > 0
    assert all("held_out" not in h and "shrink" not in h for h in results["history"])
    for name in ("model.pt", "metrics.json", "ranks.npz"):
        assert (tmp_path / "toy" / name).stat().st_size > 0


def test_run_with_holdout_reports_the_untrained_model_first(tmp_path, monkeypatch):
    results, _ = run_toy(tmp_path, monkeypatch, "--holdout", "0.3")
    assert [h["epoch"] for h in results["history"]] == [0, 1, 2]
    for h in results["history"]:
        assert h["held_out"]["n"] > 0 and h["trained_on"]["n"] > 0 and "val" in h
    assert "loss" not in results["history"][0]  # no training yet


def test_refit_trains_through_validation_and_keeps_the_last_epoch(tmp_path, monkeypatch):
    plain, inter = run_toy(tmp_path, monkeypatch)
    refit, _ = run_toy(tmp_path, monkeypatch, "--refit-epochs", "3")
    assert refit["best_epoch"] == 3 and "val" not in refit and all("val" not in h for h in refit["history"])
    assert refit["test"]["n"] == plain["test"]["n"]
    # Buckets use the counts at the start of the test period, so fewer test targets are cold.
    assert refit["test"]["n_cold"] <= plain["test"]["n_cold"]


def test_shrink_is_chosen_on_validation_and_zero_leaves_the_text_ranking(tmp_path, monkeypatch):
    chosen, inter = run_toy(tmp_path, monkeypatch, "--shrink", "1", "0.5", "0")
    assert chosen["shrink"] in (1.0, 0.5, 0.0)
    best = chosen["history"][chosen["best_epoch"] - 1]
    assert best["shrink"] == chosen["shrink"] and best["val"]["ndcg@10_macro"] == chosen["val"]["ndcg@10_macro"]

    text_only, _ = run_toy(tmp_path, monkeypatch, "--shrink", "0")
    split = chrono_split(inter)
    _, _, model = toy()
    _, item, rank = rank_targets(text_knn_fn(model.tower.text_emb), split.test, 10, "cpu")
    assert text_only["test"]["ndcg@10"] == summarize(item, rank, split.counts)["ndcg@10"]
    assert text_only["test"]["ndcg@10"] > 0


def test_batches_in_time_order():
    rng = np.random.default_rng(0)
    times = rng.integers(0, 1000, size=200)
    window = (999 - times) // 250  # window 0 holds the latest examples
    use = rng.random(200) < 0.8
    batches = train.batches_in_time_order(window, times, use, batch_size=16)
    rows = np.concatenate([idx for _, idx in batches])
    assert sorted(rows.tolist()) == np.flatnonzero(use).tolist()  # every example to train on, once
    assert (np.diff(times[rows]) >= 0).all()  # oldest first
    assert all((window[idx] == w).all() and 0 < len(idx) <= 16 for w, idx in batches)
    assert [w for w, _ in batches] == sorted((w for w, _ in batches), reverse=True)


def test_time_order_trains_every_example_once_per_epoch_oldest_first(monkeypatch):
    inter, split, model = toy()
    seen = []
    loss = model.next_day_loss

    def spy(hist, lengths, targets, **state):
        seen.append((len(hist), float(state["counts"].sum())))
        return loss(hist, lengths, targets, **state)

    monkeypatch.setattr(model, "next_day_loss", spy)
    epoch, _ = train.next_day_losses(model, inter, split, options(time_order=True), "cpu")
    for _ in epoch():
        pass
    assert sum(n for n, _ in seen) == len(split.train.history)
    # The catalog a batch is trained against only grows: later windows have counted more interactions.
    totals = [total for _, total in seen]
    assert totals == sorted(totals) and totals[0] < totals[-1]


def test_run_in_time_order(tmp_path, monkeypatch):
    results, _ = run_toy(tmp_path, monkeypatch, "--time-order", "--epochs", "1")
    assert results["best_epoch"] == 1 and results["test"]["n"] > 0


def test_run_with_the_text_mixture(tmp_path, monkeypatch):
    results, _ = run_toy(tmp_path, monkeypatch, "--text-mix", "--time-order", "--epochs", "1")
    assert results["test"]["n"] > 0 and 0 <= results["test"]["ndcg@10"] <= 1
    assert all(np.isfinite(h["loss"]) for h in results["history"])


def test_gap_run_has_no_test_results_and_select_last_keeps_the_last_epoch(tmp_path, monkeypatch):
    gap, _ = run_toy(tmp_path, monkeypatch, "--gap")
    assert "test" not in gap and gap["val"]["n"] > 0
    last, _ = run_toy(tmp_path, monkeypatch, "--select", "last", "--epochs", "3")
    assert last["best_epoch"] == 3 and last["test"]["n"] > 0


def test_load_run_scores_like_the_finished_run(tmp_path, monkeypatch):
    results, inter = run_toy(tmp_path, monkeypatch, "--time-order", "--epochs", "1", "--shrink", "0.5")
    model, args, split = train.load_run("toy")
    assert args.time_order and model.shrink == 0.5 and not model.training
    again, _ = train.evaluate(model, split.test, split.counts, args.max_len, "cpu")
    assert again["ndcg@10"] == results["test"]["ndcg@10"]


def test_rescore_ranks_with_another_factor_without_training(tmp_path, monkeypatch):
    results, _ = run_toy(tmp_path, monkeypatch, "--time-order", "--epochs", "1", "--shrink", "0.5")
    same = train.rescore(train.parse_args(["--rescore", "toy", "--shrink", "0.5", "--run-name", "again"]))
    assert same["test"] == results["test"] and same["best_epoch"] == results["best_epoch"]
    plain = train.rescore(train.parse_args(["--rescore", "toy", "--shrink", "1", "--run-name", "toy-noshrink"]))
    assert plain["shrink"] == 1.0 and plain["config"]["rescore"] == "toy" and plain["config"]["time_order"]
    ranks = np.load(tmp_path / "toy-noshrink" / "ranks.npz")
    assert ranks["test_rank"].shape == np.load(tmp_path / "toy" / "ranks.npz")["test_rank"].shape
    assert not (tmp_path / "toy-noshrink" / "model.pt").exists()  # the model stays with the run it came from


def test_check_done_names_the_options_a_finished_run_was_made_without(tmp_path, monkeypatch):
    run_toy(tmp_path, monkeypatch)
    assert train.changed_options(toy_args("--check-done")) == []
    assert train.changed_options(toy_args("--dropout", "0.2")) == ["--dropout: 0.5 -> 0.2"]


def test_option_changes_leave_out_the_name_and_options_without_effect():
    now = vars(train.parse_args("--tower id --refit-epochs 5 --run-name select/a".split()))
    assert train.option_changes(now, {**now, "run_name": "a", "replay": 0.5, "epochs": 30}) == []
    assert train.option_changes(now, {**now, "refit_epochs": 4}) == ["--refit-epochs: 4 -> 5"]
    replayed = vars(train.parse_args("--tower sum --objective next-day --replay-days 70".split()))
    assert train.option_changes(replayed, {**replayed, "replay": 0.5}) == ["--replay: 0.5 -> 1.0"]
    # A run made before --text-encoder existed used the default encoder.
    defaults = vars(train.parse_args([]))
    older = {k: v for k, v in replayed.items() if k != "text_encoder"}
    assert train.option_changes(replayed, older, defaults) == []
    other = {**replayed, "text_encoder": "intfloat/e5-base-v2"}
    assert train.option_changes(other, older, defaults) == [f"--text-encoder: {defaults['text_encoder']!r} -> 'intfloat/e5-base-v2'"]


def test_an_interrupted_run_resumes_from_its_last_epoch(tmp_path, monkeypatch):
    whole, _ = run_toy(tmp_path / "whole", monkeypatch, "--epochs", "3")
    saves, save = [], train.save_checkpoint

    def save_twice_then_stop(path, state):
        save(path, state)
        saves.append(state["epoch"])
        if len(saves) == 2:
            raise KeyboardInterrupt  # taken away after its second epoch

    monkeypatch.setattr(train, "save_checkpoint", save_twice_then_stop)
    try:
        run_toy(tmp_path / "cut", monkeypatch, "--epochs", "3")
    except KeyboardInterrupt:
        pass
    assert (tmp_path / "cut" / "toy" / "checkpoint.pt").exists()
    assert not (tmp_path / "cut" / "toy" / "metrics.json").exists()
    resumed, _ = run_toy(tmp_path / "cut", monkeypatch, "--epochs", "3")
    assert saves == [1, 2, 3]  # the second start trained epoch 3 alone
    assert [h["epoch"] for h in resumed["history"]] == [1, 2, 3]
    for a, b in zip(whole["history"], resumed["history"]):
        assert abs(a["loss"] - b["loss"]) < 1e-5 and abs(a["val"]["ndcg@10"] - b["val"]["ndcg@10"]) < 1e-5
    assert resumed["best_epoch"] == whole["best_epoch"]
    assert abs(resumed["test"]["ndcg@10"] - whole["test"]["ndcg@10"]) < 1e-5
    assert not (tmp_path / "cut" / "toy" / "checkpoint.pt").exists()  # removed once the run is finished



def test_a_checkpoint_made_with_other_options_is_not_resumed(tmp_path, monkeypatch, capsys):
    saves, save = [], train.save_checkpoint

    def save_once_then_stop(path, state):
        save(path, state)
        saves.append(state["epoch"])
        if len(saves) == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(train, "save_checkpoint", save_once_then_stop)
    try:
        run_toy(tmp_path, monkeypatch, "--epochs", "3")
    except KeyboardInterrupt:
        pass
    run_toy(tmp_path, monkeypatch, "--epochs", "3", "--lr", "0.002")
    assert "not resuming" in capsys.readouterr().out
    assert saves == [1, 1, 2, 3]  # started over
