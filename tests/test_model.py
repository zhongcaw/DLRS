import numpy as np
import pytest
import torch

from coldrec.model import TOWERS, ItemTower, SASRec

COUNTS = np.array([0, 5, 0, 30, 2, 1, 0, 12])  # items 2 and 6 are new
TEXT = np.random.default_rng(0).normal(size=(len(COUNTS), 6)).astype(np.float32)
TEXT[0] = 0


def build(kind, **kw):
    torch.manual_seed(0)
    tower = ItemTower(kind, COUNTS, dim=8, text_emb=None if kind == "id" else TEXT, **kw)
    return SASRec(tower, dim=8, max_len=6, n_layers=2, n_heads=2, dropout=0.1)


@pytest.mark.parametrize("kind", TOWERS)
def test_shapes_and_padding_row(kind):
    model = build(kind).eval()
    items = model.tower()
    assert items.shape == (len(COUNTS), 8)
    assert torch.all(items[0] == 0)
    scores = model.score(torch.tensor([[1, 3, 0, 0], [4, 5, 7, 1]]), torch.tensor([2, 4]))
    assert scores.shape == (2, len(COUNTS)) and torch.isfinite(scores).all()


@pytest.mark.parametrize("kind", TOWERS)
def test_no_position_sees_later_items_or_padding(kind):
    model = build(kind).eval()
    items = model.tower()
    a = model.encode(torch.tensor([[1, 3, 4, 5]]), items)
    b = model.encode(torch.tensor([[1, 3, 7, 1]]), items)  # same first two items
    c = model.encode(torch.tensor([[1, 3, 0, 0, 0, 0]]), items)  # right-padded
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-6)
    assert torch.allclose(a[:, :2], c[:, :2], atol=1e-6)
    assert not torch.allclose(a[:, 2:], b[:, 2:], atol=1e-6)


@pytest.mark.parametrize("kind", ["sum", "gate", "threshold"])
def test_new_items_are_embedded_from_text_alone(kind):
    model = build(kind).eval()
    before = model.tower()
    with torch.no_grad():
        model.tower.id_emb.weight[[2, 6]] += 5.0  # the ID rows of new items are never used
    after = model.tower()
    assert torch.allclose(before, after)
    with torch.no_grad():
        model.tower.id_emb.weight[3] += 5.0
    assert not torch.allclose(before[3], model.tower()[3])


@pytest.mark.parametrize("kind", ["gate", "threshold"])
def test_id_dropout_treats_items_as_new(kind):
    model = build(kind, id_dropout=1.0)
    reference = build(kind)
    reference.tower.counts.zero_()  # every item is new
    reference.load_state_dict(model.state_dict(), strict=False)
    reference.tower.counts.zero_()
    model.train()
    assert torch.allclose(model.tower(), reference.eval().tower(), atol=1e-6)
    # Dropout is a training-time operation only.
    assert not torch.allclose(model.eval().tower(), reference.tower(), atol=1e-6)


def test_sum_id_dropout_hides_the_id_but_keeps_the_count():
    model = build("sum", id_dropout=1.0).train()
    with torch.no_grad():
        model.tower.count_emb.weight.normal_()  # make the count vectors matter
    no_ids = model.tower(id_counts=torch.zeros(len(COUNTS)))  # same counts, no item has a usable ID
    assert torch.allclose(model.tower(), no_ids, atol=1e-6)
    everything_new = model.tower(counts=torch.zeros(len(COUNTS)))
    assert not torch.allclose(no_ids[3], everything_new[3], atol=1e-6)  # item 3 keeps its count of 30
    assert not torch.allclose(model.eval().tower(), no_ids, atol=1e-6)  # dropout is for training only


def test_items_can_have_a_count_without_a_usable_id():
    model = build("sum").eval()
    before = model.tower()
    model.tower.id_counts[3] = 0  # item 3 was first seen too recently for its ID to be trained
    after = model.tower()
    assert torch.allclose(before[[1, 2, 4, 5, 6, 7]], after[[1, 2, 4, 5, 6, 7]]) and not torch.allclose(before[3], after[3])
    with torch.no_grad():
        model.tower.id_emb.weight[3] += 5.0
    assert torch.allclose(model.tower()[3], after[3])
    # A replayed catalog decides ID use from its own counts, not from id_counts.
    assert torch.allclose(model.tower(counts=model.tower.counts)[3], before[3] + 5.0)


def test_gate_and_threshold_alpha():
    gate = build("gate").tower
    alpha = gate.alpha()
    assert alpha.shape == (len(COUNTS),) and ((alpha > 0) & (alpha < 1)).all()
    with torch.no_grad():
        gate.gate_text.weight.zero_()
        gate.gate_count.fill_(1.0)
    order = np.argsort(COUNTS[1:], kind="stable")
    assert np.all(np.diff(gate.alpha()[1:].numpy()[order]) >= 0)  # more interactions, more weight on the ID

    threshold = build("threshold", threshold=5).tower
    assert threshold.alpha().tolist() == [0, 1, 0, 1, 0, 0, 0, 1]


def test_id_tower_rejects_id_dropout():
    with pytest.raises(AssertionError):
        ItemTower("id", COUNTS, dim=8, id_dropout=0.1)


@pytest.mark.parametrize("kind", TOWERS)
def test_training_reduces_loss_and_never_targets_new_items(kind):
    model = build(kind, **({"id_dropout": 0.2} if kind in ("sum", "gate", "threshold") else {}))
    inp = torch.tensor([[1, 3, 4, 5, 7], [7, 5, 4, 0, 0], [3, 1, 0, 0, 0]])
    tgt = torch.tensor([[3, 4, 5, 7, 1], [5, 4, 3, 0, 0], [1, 7, 0, 0, 0]])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(150):
        loss = model.loss(inp, tgt)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all() and np.mean(losses[-5:]) < 0.8 * np.mean(losses[:5])
    assert model.candidates.tolist() == [False, True, False, True, True, True, False, True]


@pytest.mark.parametrize("kind", ["sum", "gate", "threshold"])
def test_counts_of_another_time_decide_which_items_are_new(kind):
    model = build(kind).eval()
    earlier = torch.tensor(COUNTS, dtype=torch.float32)
    earlier[3] = 0  # item 3 had not been seen yet
    then, now = model.tower(earlier), model.tower()
    assert torch.allclose(then[[1, 2, 4, 5, 6, 7]], now[[1, 2, 4, 5, 6, 7]]) and not torch.allclose(then[3], now[3])
    with torch.no_grad():
        model.tower.id_emb.weight[3] += 5.0
    assert torch.allclose(model.tower(earlier)[3], then[3])  # embedded from text alone


@pytest.mark.parametrize("kind", TOWERS)
def test_next_day_loss(kind):
    model = build(kind)
    hist = torch.tensor([[1, 3, 0], [4, 5, 7], [3, 0, 0]])
    lengths = torch.tensor([2, 3, 1])
    targets = torch.tensor([[4, 5], [1, 0], [7, 0]])
    # With a one-item catalog the target has probability one.
    only_one = torch.zeros(len(COUNTS), dtype=torch.bool)
    only_one[7] = True
    assert model.next_day_loss(hist[2:], lengths[2:], targets[2:], candidates=only_one).item() == pytest.approx(0.0, abs=1e-6)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(150):
        loss = model.next_day_loss(hist, lengths, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all() and np.mean(losses[-5:]) < 0.8 * np.mean(losses[:5])


def test_min_count_ignores_the_ids_of_rarely_seen_items():
    model = build("sum", min_count=5).eval()  # items 4 (2 interactions) and 5 (1) lose their IDs
    before = model.tower()
    with torch.no_grad():
        model.tower.id_emb.weight[[2, 4, 5, 6]] += 5.0
    assert torch.allclose(before, model.tower())
    with torch.no_grad():
        model.tower.id_emb.weight[1] += 5.0  # item 1 has exactly 5 interactions: its ID is used
    assert not torch.allclose(before[1], model.tower()[1])


def test_count_vector_is_shared_by_items_of_similar_count():
    model = build("sum").eval()
    before = model.tower()
    with torch.no_grad():  # counts 0 | 1 | 2-3 | 4-7 | 8-15 | 16-31 fall in ranges 0 to 5
        model.tower.count_emb.weight[2] += 1.0  # item 4 has 2 interactions
        model.tower.count_emb.weight[0] += 2.0  # items 2 and 6 are new
    change = (model.tower() - before).mean(1)
    assert torch.allclose(change, torch.tensor([0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0]), atol=1e-6)
    counts = torch.tensor([0.0, 1, 2, 3, 4, 7, 8, 5000])
    ranges = torch.log2(counts.clamp(min=0.5)).floor().long().add(1).clamp(max=model.tower.COUNT_RANGES - 1)
    assert ranges.tolist() == [0, 1, 2, 2, 3, 3, 4, 11]


def test_text_skip_adds_the_text_nearest_neighbour_scores():
    torch.manual_seed(0)
    unit_text = torch.nn.functional.normalize(torch.as_tensor(TEXT), dim=-1)  # rows of unit length; padding stays zero
    plain = SASRec(ItemTower("sum", COUNTS, dim=8, text_emb=unit_text), dim=8, max_len=6, dropout=0.1).eval()
    skip = SASRec(ItemTower("sum", COUNTS, dim=8, text_emb=unit_text), dim=8, max_len=6, dropout=0.1, text_skip=True).eval()
    skip.load_state_dict(plain.state_dict(), strict=False)
    hist, lengths = torch.tensor([[1, 3, 0], [4, 5, 7]]), torch.tensor([2, 3])
    profile = torch.nn.functional.normalize(unit_text[hist].sum(1), dim=-1)
    assert torch.allclose(skip.score(hist, lengths), plain.score(hist, lengths) + 10.0 * profile @ unit_text.T, atol=1e-5)

    loss = skip.next_day_loss(hist, lengths, torch.tensor([[4, 0], [1, 3]]))
    loss.backward()
    assert skip.text_scale.grad is not None and skip.text_scale.grad.abs() > 0
    with pytest.raises(AssertionError):
        skip.loss(hist, hist)


def _unit_text_model(**kw):
    torch.manual_seed(0)
    unit_text = torch.nn.functional.normalize(torch.as_tensor(TEXT), dim=-1)
    return SASRec(ItemTower("sum", COUNTS, dim=8, text_emb=unit_text), dim=8, max_len=6, dropout=0.1, **kw).eval()


def test_text_query_starts_as_the_plain_mean_and_then_moves_it():
    plain, moved = _unit_text_model(text_skip=True), _unit_text_model(text_skip=True, text_query=True)
    moved.load_state_dict(plain.state_dict(), strict=False)
    hist, lengths = torch.tensor([[1, 3, 0], [4, 5, 7]]), torch.tensor([2, 3])
    assert torch.allclose(moved.score(hist, lengths), plain.score(hist, lengths), atol=1e-6)
    with torch.no_grad():
        moved.text_query.weight.normal_()
    assert not torch.allclose(moved.score(hist, lengths), plain.score(hist, lengths), atol=1e-3)
    with pytest.raises(AssertionError):
        _unit_text_model(text_query=True)


def test_without_the_encoder_only_the_text_path_depends_on_the_history():
    hist, lengths = torch.tensor([[1, 3, 0], [4, 5, 7]]), torch.tensor([2, 3])
    scores = _unit_text_model(encoder=False).score(hist, lengths)
    assert torch.allclose(scores[0], scores[1])  # same scores for every user
    scores = _unit_text_model(encoder=False, text_skip=True).score(hist, lengths)
    assert not torch.allclose(scores[0], scores[1])


def test_shrink_scales_only_the_trained_part_when_ranking():
    model = _unit_text_model(text_skip=True)
    hist, lengths = torch.tensor([[1, 3, 0], [4, 5, 7]]), torch.tensor([2, 3])
    full = model.score(hist, lengths)
    model.shrink = 0.0
    profile = torch.nn.functional.normalize(model.tower.text_emb[hist].sum(1), dim=-1)
    assert torch.allclose(model.score(hist, lengths), 10.0 * profile @ model.tower.text_emb.T, atol=1e-5)
    model.shrink = 0.5
    assert torch.allclose(model.score(hist, lengths), (full + 10.0 * profile @ model.tower.text_emb.T) / 2, atol=1e-5)
    # Training does not use it.
    targets = torch.tensor([[4, 0], [1, 3]])
    shrunk = model.next_day_loss(hist, lengths, targets)
    model.shrink = 1.0
    assert torch.equal(shrunk, model.next_day_loss(hist, lengths, targets))


def test_text_mix_is_a_gated_mixture_of_the_two_distributions():
    summed, mixed = _unit_text_model(text_skip=True), _unit_text_model(text_skip=True, text_mix=True)
    mixed.load_state_dict(summed.state_dict(), strict=False)
    hist, lengths = torch.tensor([[1, 3, 0], [4, 5, 7]]), torch.tensor([2, 3])
    log_prob = mixed.score(hist, lengths)
    assert torch.allclose(log_prob[:, 1:].exp().sum(1), torch.ones(2), atol=1e-5)  # a distribution over the items
    assert (log_prob[:, 0] < -1e8).all()  # padding is not a candidate

    profile = torch.nn.functional.normalize(mixed.tower.text_emb[hist].sum(1), dim=-1)
    text = (10.0 * profile @ mixed.tower.text_emb.T)[:, 1:]
    trained = (summed.score(hist, lengths) - 10.0 * profile @ mixed.tower.text_emb.T)[:, 1:]
    half = 0.5 * text.softmax(-1) + 0.5 * trained.softmax(-1)
    assert torch.allclose(log_prob[:, 1:].exp(), half, atol=1e-5)  # the gate starts at one half
    # With the gate pushed to either side, the ranking is that of one part alone.
    with torch.no_grad():
        mixed.mix_gate.bias.fill_(20.0)
    assert torch.equal(mixed.score(hist, lengths)[:, 1:].argsort(-1), text.argsort(-1))
    with torch.no_grad():
        mixed.mix_gate.bias.fill_(-20.0)
    assert torch.equal(mixed.score(hist, lengths)[:, 1:].argsort(-1), trained.argsort(-1))

    # The loss normalizes over the candidates of the batch and trains the gate.
    with torch.no_grad():
        mixed.mix_gate.bias.zero_()
    candidates = torch.tensor([False, True, True, True, True, True, False, False])
    loss = mixed.next_day_loss(hist[:1], lengths[:1], torch.tensor([[4, 5]]), candidates=candidates)
    loss.backward()
    assert torch.isfinite(loss) and mixed.mix_gate.bias.grad.abs() > 0
    assert all(torch.isfinite(p.grad).all() for p in mixed.parameters() if p.grad is not None)
    with pytest.raises(AssertionError):
        _unit_text_model(text_mix=True)


def test_text_decay_weights_the_text_query_towards_recent_items():
    plain, recent = _unit_text_model(text_skip=True), _unit_text_model(text_skip=True, text_decay=0.5)
    recent.load_state_dict(plain.state_dict())
    hist, lengths = torch.tensor([[1, 3, 0], [4, 5, 7]]), torch.tensor([2, 3])
    text = plain.tower.text_emb
    trained = plain.score(hist, lengths) - 10.0 * torch.nn.functional.normalize(text[hist].sum(1), dim=-1) @ text.T
    # Second user: items 4, 5, 7 with weights 0.25, 0.5, 1; padding of the first user has no weight.
    query = torch.nn.functional.normalize(
        torch.stack([0.5 * text[1] + text[3], 0.25 * text[4] + 0.5 * text[5] + text[7]]), dim=-1)
    assert torch.allclose(recent.score(hist, lengths), trained + 10.0 * query @ text.T, atol=1e-5)
    assert not torch.allclose(recent.score(hist, lengths), plain.score(hist, lengths), atol=1e-3)


def test_text_nearest_adds_the_similarity_to_the_closest_recent_item():
    plain, near = _unit_text_model(text_skip=True), _unit_text_model(text_skip=True, text_nearest=2)
    near.load_state_dict(plain.state_dict())
    hist, lengths = torch.tensor([[1, 3, 0], [4, 5, 7]]), torch.tensor([2, 3])
    text = plain.tower.text_emb
    closest = torch.stack([torch.maximum(text @ text[3], text @ text[1]), torch.maximum(text @ text[7], text @ text[5])])
    profile = torch.nn.functional.normalize(text[hist].sum(1), dim=-1) @ text.T
    trained = plain.score(hist, lengths) - 10.0 * profile
    assert torch.allclose(near.score(hist, lengths), trained + 10.0 * (profile + closest) / 2, atol=1e-5)


def test_text_attention_starts_from_the_fixed_decay_and_can_learn_other_weights():
    fixed, learned = _unit_text_model(text_skip=True, text_decay=0.5), _unit_text_model(text_skip=True, text_decay=0.5, text_attention=True)
    learned.load_state_dict(fixed.state_dict(), strict=False)
    hist, lengths = torch.tensor([[1, 3, 0], [4, 5, 7]]), torch.tensor([2, 3])
    assert torch.allclose(learned.score(hist, lengths), fixed.score(hist, lengths), atol=1e-5)
    # The query weights train: a step changes them, and the scores move away from the fixed ones.
    learned.train()
    loss = learned.next_day_loss(hist, lengths, torch.tensor([[4, 0], [1, 3]]))
    loss.backward()
    assert learned.attn_query.weight.grad.abs().sum() > 0 and learned.attn_age.grad.abs() > 0
    with torch.no_grad():
        learned.attn_query.weight.normal_()
    learned.eval()
    assert not torch.allclose(learned.score(hist, lengths), fixed.score(hist, lengths), atol=1e-3)
    with pytest.raises(AssertionError):
        _unit_text_model(text_attention=True)


def test_centred_text_vectors_put_unrelated_items_near_zero():
    from coldrec.text import centred

    rng = np.random.default_rng(0)
    emb = np.zeros((101, 8), dtype=np.float32)
    emb[1:] = rng.normal(size=(100, 8)) + 3.0  # every item shares one direction, as with e5
    emb[1:] /= np.linalg.norm(emb[1:], axis=1, keepdims=True)
    known = np.zeros(101, bool)
    known[1:61] = True  # items seen in training
    out = centred(emb, known)
    assert (out[0] == 0).all() and np.allclose(np.linalg.norm(out[1:], axis=1), 1.0)
    assert (emb[1:] @ emb[1:].T).mean() > 0.9 and abs((out[1:61] @ out[1:61].T)[np.triu_indices(60, 1)].mean()) < 0.1
    # Only the known items set the mean: changing an unknown item leaves the others as they were.
    changed = emb.copy()
    changed[100] = -changed[100]
    assert np.allclose(centred(changed, known)[1:100], out[1:100])


def test_matched_scale_gives_a_narrow_encoder_a_larger_weight(monkeypatch):
    from coldrec import text

    rng = np.random.default_rng(0)
    wide = rng.normal(size=(201, 16)).astype(np.float32)
    narrow = wide + 4.0  # the same items, all much alike, as with e5
    for emb in (wide, narrow):
        emb[1:] /= np.linalg.norm(emb[1:], axis=1, keepdims=True)
    monkeypatch.setattr(text, "item_embeddings", lambda name, encoder=text.ENCODER: wide if encoder == text.ENCODER else narrow)
    known = np.ones(201, bool)
    known[0] = False
    assert text.matched_scale("toy", text.ENCODER, known) == 10.0
    ratio = text.similarity_spread(wide, known) / text.similarity_spread(narrow, known)
    assert ratio > 2 and np.isclose(text.matched_scale("toy", "narrow", known), 10.0 * ratio)
