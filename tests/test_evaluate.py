import numpy as np
import pytest
import torch

from coldrec.data import EvalSet
from coldrec.evaluate import bucket_of, rank_targets, summarize


def fixed_scores(values):
    row = torch.tensor(values)
    return lambda hist, lengths, users: row.expand(len(hist), -1).clone()


def test_ranks_ignore_history_and_other_targets():
    # items:             pad   1    2    3    4    5
    score_fn = fixed_scores([9.0, 0.9, 0.5, 0.1, 0.7, 0.3])
    eval_set = EvalSet(np.array([0]), [np.array([1])], [np.array([2, 3])])
    example, item, rank = rank_targets(score_fn, eval_set, max_len=4, device="cpu")
    # Item 1 is history; among {4, 5}, item 2 is beaten once and item 3 twice.
    assert example.tolist() == [0, 0] and item.tolist() == [2, 3] and rank.tolist() == [2, 3]


def test_ties_count_against_the_target():
    eval_set = EvalSet(np.array([0]), [np.array([1])], [np.array([2])])
    _, _, rank = rank_targets(fixed_scores([0.0] * 6), eval_set, max_len=4, device="cpu")
    assert rank.tolist() == [4]  # tied with items 3, 4, 5


def test_empty_filtered_history_uses_fallback():
    keep = np.array([False, False, True, True, True, True])  # item 1 is unknown to the model
    fallback = torch.tensor([0.0, 0.0, 1.0, 5.0, 4.0, 3.0])
    eval_set = EvalSet(np.array([0]), [np.array([1])], [np.array([2])])
    score_fn = fixed_scores([0.0, 0.0, 9.0, 0.0, 0.0, 0.0])
    _, _, rank = rank_targets(score_fn, eval_set, max_len=4, device="cpu", keep=keep, fallback=fallback)
    assert rank.tolist() == [4]  # ranked by the fallback, where items 3, 4, 5 score higher
    with pytest.raises(AssertionError):
        rank_targets(score_fn, eval_set, max_len=4, device="cpu", keep=keep)


def test_summarize_buckets():
    counts = np.array([0, 0, 1, 20, 21, 500])
    assert bucket_of(counts[1:]).tolist() == [0, 1, 1, 2, 2]
    items = np.array([1, 1, 2, 4, 5])
    ranks = np.array([1, 11, 2, 3, 100])
    m = summarize(items, ranks, counts)
    assert (m["n"], m["n_cold"], m["n_tail"], m["n_head"]) == (5, 2, 1, 2)
    assert m["recall@10"] == pytest.approx(3 / 5)
    assert m["ndcg@10_cold"] == pytest.approx(0.5)
    assert m["ndcg@10_tail"] == pytest.approx(1 / np.log2(3))
    assert m["ndcg@10_head"] == pytest.approx(0.25)
    assert m["ndcg@10"] == pytest.approx((1 + 0 + 1 / np.log2(3) + 0.5 + 0) / 5)
    assert m["ndcg@10_cold_per_item"] == pytest.approx(0.5)
    assert m["ndcg@10_macro"] == pytest.approx((0.5 + 1 / np.log2(3) + 0.25) / 3)
