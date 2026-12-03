import numpy as np
import torch

from coldrec.combine import FUSION_ONLY, ID_ONLY, combined_ranks, gate_scores, id_distribution, popularity_scores
from coldrec.evaluate import rank_targets
from coldrec.model import ItemTower, SASRec
from coldrec.train import model_score_fn

from test_train import toy


def id_model(split):
    torch.manual_seed(1)
    return SASRec(ItemTower("id", split.counts, 16), 16, max_len=10, dropout=0.0).eval()


def id_alone_ranks(model, split):
    """The ID model's ranks as coldrec.train.evaluate computes them."""
    counts = torch.as_tensor(split.counts, dtype=torch.float32)
    return rank_targets(model_score_fn(model), split.test, 10, "cpu", keep=split.counts > 0, fallback=torch.log1p(counts))


def test_id_distribution_puts_no_weight_on_items_without_an_id():
    _, split, _ = toy()
    model = id_model(split)
    known = np.flatnonzero(split.counts > 0)
    hist, lengths = torch.as_tensor(np.array([known[:2], [0, 0]])), torch.tensor([2, 0])
    p = id_distribution(model, hist, lengths).exp()
    assert torch.allclose(p.sum(1), torch.ones(2)) and (p[:, split.counts == 0] == 0).all()
    assert torch.allclose(p[0, known], model.score(hist[:1], lengths[:1])[0, known].softmax(-1))
    # An empty history: the popularity ranking of the items with an ID.
    counts = torch.as_tensor(split.counts[known], dtype=torch.float32)
    assert torch.allclose(p[1, known], torch.log1p(counts).softmax(-1))


def test_the_extreme_gates_rank_like_each_model_alone():
    _, split, fusion = toy()
    fusion.eval()
    model = id_model(split)
    ranks, items = combined_ranks(model, fusion, split.test, gate_scores, [FUSION_ONLY, ID_ONLY])
    _, fusion_items, fusion_ranks = rank_targets(lambda h, n, u: fusion.score(h, n), split.test, 10, "cpu")
    assert (items == fusion_items).all() and (ranks[FUSION_ONLY] == fusion_ranks).all()
    _, _, id_ranks = id_alone_ranks(model, split)
    seen = split.counts[items] > 0  # the ID model ranks items it has never seen last, in no order
    assert (ranks[ID_ONLY][seen] == id_ranks[seen]).all()
    assert (ranks[ID_ONLY][~seen] > (split.counts > 0).sum() - 20).all()


def test_the_popularity_term_starts_from_the_id_model_and_favours_frequent_items():
    _, split, _ = toy()
    model = id_model(split)
    ranks, items = combined_ranks(model, None, split.test, popularity_scores, [0.0, 1.0])
    _, id_items, id_ranks = id_alone_ranks(model, split)
    seen = split.counts[items] > 0
    assert (items == id_items).all() and (ranks[0.0][seen] == id_ranks[seen]).all()
    # With the term, targets among the most frequent items move up and the others down.
    frequent = seen & (split.counts[items] >= np.quantile(split.counts[items][seen], 0.75))
    assert ranks[1.0][frequent].mean() < ranks[0.0][frequent].mean()
    assert ranks[1.0][seen & ~frequent].mean() > ranks[0.0][seen & ~frequent].mean()
