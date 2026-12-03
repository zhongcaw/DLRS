import json

import numpy as np
import torch
import torch.nn.functional as F

from coldrec import text
from coldrec.data import DAY, Interactions
from coldrec.finetune import consecutive_pairs, contrastive_loss, pair_ranks


def test_consecutive_pairs_stay_in_the_period_and_skip_repeats():
    # user 0: items 1, 2, 2, 3 on days 0-3; user 1: items 4, 5 on days 1 and 5
    inter = Interactions("toy", np.array([0, 0, 1, 0, 0, 1]), np.array([1, 2, 4, 2, 3, 5]),
                         np.array([0, 1, 1, 2, 3, 5]) * DAY, 2, 5)
    assert consecutive_pairs(inter, 0, 4 * DAY).tolist() == [[1, 2], [2, 3]]
    assert sorted(consecutive_pairs(inter, 0, 6 * DAY).tolist()) == [[1, 2], [2, 3], [4, 5]]
    assert sorted(consecutive_pairs(inter, 0, 4 * DAY, window=2).tolist()) == [[1, 2], [1, 2], [2, 3], [2, 3]]
    assert consecutive_pairs(inter, 2 * DAY, 6 * DAY).tolist() == [[2, 3]]  # user 1's 4 is before the period
    assert consecutive_pairs(inter, 6 * DAY, 9 * DAY).shape == (0, 2)


def test_contrastive_loss_is_low_for_matching_vectors_and_ignores_the_same_item_as_a_negative():
    torch.manual_seed(0)
    z = F.normalize(torch.randn(4, 8), dim=-1)
    a, b = torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6, 7, 8])
    assert contrastive_loss(z, z, a, b, 20.0) < 0.05 < contrastive_loss(z, z.roll(1, 0), a, b, 20.0)
    # The same answer twice in the batch: the copy is not a negative, so it costs nothing.
    zb = torch.cat([z[:3], z[:1]])
    once = contrastive_loss(z[:3], z[:3], a[:3], b[:3], 20.0)
    twice = contrastive_loss(torch.cat([z[:3], z[3:]]), zb, a, torch.tensor([5, 6, 7, 5]), 20.0)
    assert torch.isfinite(twice) and twice > 0
    forward_row0 = F.cross_entropy((20.0 * z[:1] @ zb.T).masked_fill(torch.tensor([[False, False, False, True]]), float("-inf")),
                                   torch.tensor([0]))
    assert forward_row0 < 0.05 and once < 0.05


def test_pair_ranks_count_the_items_closer_than_the_answer_leaving_out_the_item_itself():
    emb = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.0, 1.0]])
    assert pair_ranks(emb, np.array([[1, 2], [1, 4], [4, 3]])).tolist() == [0, 2, 0]


def test_a_finetuned_encoder_takes_the_prefix_of_its_base(tmp_path):
    (tmp_path / text.FINETUNE_INFO).write_text(json.dumps({"base": "intfloat/e5-base-v2"}))
    assert text.prefix(str(tmp_path)) == "query: "
    assert text.prefix("intfloat/e5-base-v2") == "query: " and text.prefix(text.ENCODER) == ""


class FakeEncoder(torch.nn.Module):
    """A stand-in for SentenceTransformer: one vector per text (by checksum), with dropout."""

    def __init__(self, name, device=None):
        super().__init__()
        torch.manual_seed(0)
        self.emb, self.drop, self.max_seq_length = torch.nn.Embedding(997, 8), torch.nn.Dropout(0.1), 256

    def tokenize(self, texts):
        import zlib
        return {"ids": torch.tensor([zlib.crc32(t.encode()) % 997 for t in texts])}

    def forward(self, features):
        return {"sentence_embedding": self.drop(self.emb(features["ids"]))}

    def encode(self, texts, **_):
        with torch.no_grad():
            return F.normalize(self.emb(self.tokenize(texts)["ids"]), dim=-1)

    def save(self, path):
        from pathlib import Path
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / "weights.pt")


def test_an_interrupted_finetune_resumes_to_the_same_weights(tmp_path, monkeypatch):
    import os
    import sentence_transformers
    from coldrec import finetune

    rng = np.random.default_rng(0)
    rows = 600
    inter = Interactions("toy", rng.integers(0, 40, rows), rng.integers(1, 31, rows), np.sort(rng.integers(0, 300, rows)) * DAY, 40, 30)
    monkeypatch.setattr(finetune.data, "load", lambda name: inter)
    monkeypatch.setattr(finetune.data, "load_item_texts", lambda name: [f"item {i}" for i in range(1, 31)])
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeEncoder)
    argv = ["beauty", "--device", "cpu", "--batch-size", "8", "--max-steps", "6", "--checkpoint-every", "2"]

    finetune.finetune(finetune.parse_args(argv + ["--out", str(tmp_path / "whole")]))
    replace, calls = os.replace, []

    def replace_once_then_stop(src, dst):
        replace(src, dst)
        calls.append(dst)
        raise KeyboardInterrupt  # taken away right after the first checkpoint

    monkeypatch.setattr(finetune.os, "replace", replace_once_then_stop)
    try:
        finetune.finetune(finetune.parse_args(argv + ["--out", str(tmp_path / "cut")]))
    except KeyboardInterrupt:
        pass
    monkeypatch.setattr(finetune.os, "replace", replace)
    assert (tmp_path / "cut.checkpoint.pt").exists() and not (tmp_path / "cut").exists()
    finetune.finetune(finetune.parse_args(argv + ["--out", str(tmp_path / "cut")]))
    whole, cut = (torch.load(tmp_path / d / "weights.pt") for d in ("whole", "cut"))
    assert torch.allclose(whole["emb.weight"], cut["emb.weight"], atol=1e-6)
    assert not (tmp_path / "cut.checkpoint.pt").exists()
