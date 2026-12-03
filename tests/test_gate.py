import numpy as np
import torch

from coldrec import data
from coldrec.combine import combined_ranks, gate_scores
from coldrec.gate import (Examples, Gate, fit, item_features, mean_loss, standardize, stream_ranks, user_features,
                          warm_start)

from test_combine import id_model
from test_train import toy

DAY = data.DAY


def test_item_features_use_only_interactions_before_the_cutoff():
    inter, split, _ = toy()
    cutoff = split.train_end
    later = inter.time >= cutoff
    changed = data.Interactions(inter.name, inter.user, np.where(later, 1, inter.item), inter.time,
                                inter.num_users, inter.num_items)
    x = item_features(inter, cutoff)
    assert np.array_equal(x, item_features(changed, cutoff))
    n = np.bincount(inter.item[~later], minlength=inter.num_items + 1)
    assert np.allclose(x[:, 0], np.log1p(n)) and np.array_equal(x[:, 1] == 1, n == 0)
    assert (x[n == 0, 3] == 0).all() and (x[n > 0, 3] >= 0).all()


def test_user_features_come_from_the_history_before_each_example():
    # User 0 takes item 1 (day 0, new), item 2 (day 100, new) and item 3 (day 200, first seen on day 10).
    inter = data.Interactions("tiny", np.array([0, 1, 0, 0]), np.array([1, 3, 2, 3]),
                              np.array([0, 10, 100, 200]) * DAY, 2, 3)
    examples = data.EvalSet(np.array([0, 0]), [np.array([1, 2]), np.array([1, 2, 3])],
                            [np.array([3]), np.array([1])], np.array([200, 300]) * DAY)
    x = user_features(inter, examples)
    assert np.allclose(x[0], [np.log1p(2), 1.0, np.log1p(100)])
    assert np.allclose(x[1], [np.log1p(3), 2 / 3, np.log1p(100)])


def test_a_constant_gate_ranks_like_the_plain_mixture():
    inter, split, fusion = toy()
    fusion.eval()
    model = id_model(split)
    gate = Gate(5, 4)
    with torch.no_grad():
        gate.bias.fill_(-1.0)
        gate.user_low.weight.zero_()
        gate.item_low.weight.zero_()
    xi = torch.zeros(inter.num_items + 1, 4)
    ranks, items, alpha = stream_ranks(gate, model, fusion, split.test, inter, xi, torch.zeros(5), torch.ones(5))
    expected, expected_items = combined_ranks(model, fusion, split.test, gate_scores, [(0.0, -1.0)])
    assert (items == expected_items).all() and (ranks == expected[(0.0, -1.0)]).all()
    assert np.allclose(alpha, torch.sigmoid(torch.tensor(-1.0)).item())


def test_fitting_lowers_the_loss_of_the_targets():
    inter, split, fusion = toy()
    fusion.eval()
    examples = Examples(id_model(split), fusion, split.val, inter)
    xi, _, _ = standardize(torch.as_tensor(item_features(inter, split.train_end)))
    xu, _, _ = standardize(examples.user_x)
    sets, everyone = [(examples, xu)], [np.ones(len(xu), bool)]
    start, _ = fit(sets, xi, 0, everyone)
    fitted, _ = fit(sets, xi, 5, everyone)
    assert mean_loss(fitted, sets, everyone, xi) < mean_loss(start, sets, everyone, xi)


def test_a_warm_started_gate_is_the_count_gate_it_starts_from():
    inter, split, fusion = toy()
    fusion.eval()
    model = id_model(split)
    xi, mean, std = standardize(torch.as_tensor(item_features(inter, split.train_end)))
    gate = Gate(5, 4)
    warm_start(gate, 0.5, -3.0, mean, std)
    ranks, items, _ = stream_ranks(gate, model, fusion, split.test, inter, xi, torch.zeros(5), torch.ones(5))
    expected, expected_items = combined_ranks(model, fusion, split.test, gate_scores, [(0.5, -3.0)])
    assert (items == expected_items).all() and (ranks == expected[(0.5, -3.0)]).all()
