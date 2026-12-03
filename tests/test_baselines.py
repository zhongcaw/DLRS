import numpy as np
import torch

from coldrec.baselines import bpr_mf_fn, popularity_fn, recent_text_knn, text_knn_fn
from coldrec.data import EvalSet, Split


def test_popularity_and_text_knn():
    counts = torch.tensor([0.0, 3.0, 9.0, 1.0])
    scores = popularity_fn(counts)(torch.zeros(2, 1, dtype=torch.long), None, None)
    assert scores.shape == (2, 4) and scores[0].argmax() == 2

    text = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    scores = text_knn_fn(text)(torch.tensor([[1, 0]]), None, None)  # history: item 1 plus padding
    assert scores[0, 2] > scores[0, 3]  # item 2's text is closer to item 1's


def test_bpr_mf_learns_group_preferences():
    # Users 0-9 interact with items 1-4, users 10-19 with items 5-8; item 9 is never seen.
    rng = np.random.default_rng(0)
    seqs = [rng.permutation(4)[:3] + (1 if u < 10 else 5) for u in range(20)]
    counts = np.bincount(np.concatenate(seqs), minlength=10)
    held_out = [np.setdiff1d(np.arange(1, 5) if u < 10 else np.arange(5, 9), s) for u, s in enumerate(seqs)]
    eval_set = EvalSet(np.arange(20), seqs, held_out)
    split = Split(np.arange(20), seqs, counts, eval_set, eval_set)
    score, epochs = bpr_mf_fn(split, num_users=21, device="cpu", dim=8, lr=0.05, reg=0.0, batch_size=16, epochs=60)
    assert 1 <= epochs <= 60

    scores = score(None, None, torch.arange(21))
    for u in range(20):
        own = held_out[u][0]
        other_group = np.arange(5, 9) if u < 10 else np.arange(1, 5)
        assert scores[u, own] > scores[u, other_group].max()
    assert torch.isinf(scores[:20, 9]).all()  # an unseen item is never recommended
    assert torch.equal(scores[20], torch.log1p(torch.as_tensor(counts, dtype=torch.float32)))  # unknown user


def test_recent_text_knn_follows_the_latest_items_and_picks_its_decay_on_validation():
    # Items 1-3 are one kind of text, items 4-6 another; item 0 is padding.
    text = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.9, 0.1], [0.95, 0.05], [0.0, 1.0], [0.1, 0.9], [0.05, 0.95]])
    text = torch.nn.functional.normalize(text, dim=-1)
    hist, lengths = torch.tensor([[1, 2, 4, 0]]), torch.tensor([3])  # two old items of the first kind, then one of the second
    plain = text_knn_fn(text)(hist, lengths, None)
    recent = text_knn_fn(text, decay=0.3)(hist, lengths, None)
    assert plain[0, 3] > plain[0, 5] and recent[0, 5] > recent[0, 3]
    assert torch.allclose(text_knn_fn(text, decay=1.0)(hist, lengths, None), plain)

    # Validation users go on with the kind of item they looked at last, so a decay below 1 wins.
    histories = [np.array([1, 2, 4]), np.array([4, 5, 1])]
    val = EvalSet(np.arange(2), histories, [np.array([5]), np.array([3])])
    split = Split(np.arange(2), histories, np.ones(7, dtype=np.int64), val, val)
    fn, chosen = recent_text_knn(text, split, max_len=4, device="cpu", candidates=[(1.0, 0), (0.3, 0)])
    assert chosen == {"decay": 0.3, "nearest": 0}
    assert torch.allclose(fn(hist, lengths, None), recent)


def test_nearest_similarity_looks_at_single_recent_items():
    text = torch.nn.functional.normalize(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [0.8, 0.6]]), dim=-1)
    hist, lengths = torch.tensor([[1, 3, 0], [3, 2, 1]]), torch.tensor([2, 3])
    from coldrec.text import nearest_similarity

    last = nearest_similarity(text, hist, lengths, 1)
    assert torch.allclose(last[0], text @ text[3]) and torch.allclose(last[1], text @ text[1])
    both = nearest_similarity(text, hist, lengths, 2)  # the first user has only two items, the second uses items 2 and 1
    assert torch.allclose(both[0], torch.maximum(text @ text[3], text @ text[1]))
    assert torch.allclose(both[1], torch.maximum(text @ text[1], text @ text[2]))
    assert torch.allclose(nearest_similarity(text, hist, lengths, 5)[0], both[0])  # a short history repeats its first item
    plain, added = text_knn_fn(text)(hist, lengths, None), text_knn_fn(text, nearest=2)(hist, lengths, None)
    assert torch.allclose(added, plain + both)


def test_bpr_mf_with_fixed_epochs_never_looks_at_validation():
    seqs = [np.array([1, 2, 3]), np.array([2, 3, 4])]
    counts = np.bincount(np.concatenate(seqs), minlength=6)
    empty = EvalSet(np.array([], dtype=int), [], [])
    split = Split(np.arange(2), seqs, counts, empty, empty)
    score, epochs = bpr_mf_fn(split, num_users=2, device="cpu", dim=4, batch_size=4, fixed_epochs=3)
    assert epochs == 3 and score(None, None, torch.arange(2)).shape == (2, 6)
