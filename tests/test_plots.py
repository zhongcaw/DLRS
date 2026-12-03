import json
from types import SimpleNamespace

import numpy as np

from coldrec import plots


def test_describe_orders_and_labels_runs():
    stems = ["gate-earlystop", "fusion-earlystop", "fusion", "id", "text-knn", "fusion-earlystop-noreplay", "popularity",
             "something-else"]
    ordered = sorted(stems, key=lambda s: plots.describe(s, "fusion-earlystop")[0])
    assert ordered == ["popularity", "text-knn", "id", "fusion", "fusion-earlystop", "fusion-earlystop-noreplay",
                       "gate-earlystop", "something-else"]
    assert plots.describe("gate-earlystop", "fusion-earlystop")[1:] == ("ID only + early-stop fusion, by count", True)
    assert plots.describe("gate")[1:] == ("ID only + one-pass fusion, by count", True)
    assert plots.describe("fusion", "fusion-earlystop")[1:] == ("Fusion, one pass in time order", False)
    assert plots.describe("fusion-earlystop-noreplay", "fusion-earlystop")[1:] == ("Early-stop fusion, no replay", False)
    assert plots.describe("something-else")[1:] == ("something-else", False)


def test_only_the_chosen_regime_shows_its_ablations_and_combinations(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "RUNS_DIR", tmp_path)
    for name in ("fusion", "fusion-earlystop", "gate", "gate-earlystop", "fusion-noid", "fusion-earlystop-noid"):
        (tmp_path / f"beauty-chrono-{name}-s0").mkdir()
        (tmp_path / f"beauty-chrono-{name}-s0" / "metrics.json").write_text("{}")
    assert list(plots.finished_runs("beauty", "chrono")) == ["fusion", "fusion-earlystop", "fusion-noid", "gate"]
    (tmp_path / "beauty-chrono-regime").write_text("fusion-earlystop\n")
    assert list(plots.finished_runs("beauty", "chrono")) == ["fusion", "fusion-earlystop", "fusion-earlystop-noid",
                                                             "gate-earlystop"]


def test_bucket_and_rank_figures_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(plots, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(plots.data, "load", lambda name: SimpleNamespace(num_items=500))
    rng = np.random.default_rng(0)
    for name in ("beauty-chrono-text-knn", "beauty-chrono-id-s0", "beauty-chrono-fusion-s0", "beauty-chrono-fusion-s1"):
        run = tmp_path / name
        run.mkdir()
        part = {"ndcg@10": 0.02, "ndcg@10_cold": 0.0, "ndcg@10_tail": 0.01, "ndcg@10_head": 0.04}
        (run / "metrics.json").write_text(json.dumps({"val": part, "test": part}))
        np.savez(run / "ranks.npz", test_rank=rng.integers(1, 501, size=300), test_count=rng.integers(0, 60, size=300))
    assert list(plots.finished_runs("beauty", "chrono")) == ["text-knn", "id", "fusion"]
    assert len(plots.finished_runs("beauty", "chrono")["fusion"]) == 2  # two seeds, one row

    plots.plot_buckets("beauty", "chrono", "test")
    plots.plot_ranks("beauty", "chrono", "test")
    plots.plot_count_ranges("beauty", "chrono", "test")
    for stem in ("beauty-chrono-buckets-test", "beauty-chrono-ranks-test", "beauty-chrono-count-ranges-test"):
        for ext in ("png", "pdf", "csv"):
            assert (tmp_path / "figures" / f"{stem}.{ext}").stat().st_size > 0
    table = (tmp_path / "figures" / "beauty-chrono-buckets-test.csv").read_text().splitlines()
    assert table[0].startswith("model,All targets,Cold (0)") and len(table) == 4


def test_curves_figure_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(plots, "FIGURES_DIR", tmp_path / "figures")
    run = tmp_path / "explore" / "diag-s0"
    run.mkdir(parents=True)
    part = lambda x: {"ndcg@10": x, "ndcg@10_cold": x / 2, "ndcg@10_tail": x / 4, "ndcg@10_head": 2 * x, "loss": 8 - x}
    history = [{"epoch": e, "val": part(0.02), "held_out": part(0.02 + e / 100), "trained_on": part(0.02 + e / 50)}
               for e in range(4)]
    (run / "metrics.json").write_text(json.dumps({"history": history}))

    plots.plot_curves("beauty", "explore/diag-s0")
    stem = "beauty-curves-explore-diag-s0"
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "figures" / f"{stem}.{ext}").stat().st_size > 0
    table = (tmp_path / "figures" / f"{stem}.csv").read_text().splitlines()
    assert table[0] == "epoch,set,All targets,Cold targets,Tail targets,Head targets,loss"
    assert len(table) == 1 + 4 * 3 and table[-1].startswith("3,Validation period,0.02,")
