"""Frozen text embeddings of the items, computed once and cached on disk, and the text query of a history."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
# Encoders trained with an instruction in front of every text; for comparing texts with each other
# the e5 models expect "query: " on both sides.
PREFIXES = {"intfloat/e5-base-v2": "query: ", "intfloat/e5-large-v2": "query: "}
# A fine-tuned encoder (coldrec.finetune) is a directory with this file, naming the encoder it started from.
FINETUNE_INFO = "coldrec_finetune.json"
# Every encoder reads at most this many tokens of an item's text, the limit of the default one, so
# that encoders are compared on the same text.
MAX_TOKENS = 256


def prefix(encoder: str) -> str:
    """What the encoder expects in front of every text; a fine-tuned encoder, what its base expects."""
    info = Path(encoder) / FINETUNE_INFO
    if info.exists():
        with open(info) as f:
            encoder = json.load(f)["base"]
    return PREFIXES.get(encoder, "")


def item_embeddings(name: str, encoder: str = ENCODER) -> np.ndarray:
    """[num_items + 1, dim] float32; row 0 (padding) is zero."""
    path = data.prepare(name) / f"text_{encoder.rsplit('/', 1)[-1]}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer  # slow import, only needed here

    texts = [prefix(encoder) + t for t in data.load_item_texts(name)]
    model = SentenceTransformer(encoder)
    model.max_seq_length = min(model.max_seq_length, MAX_TOKENS)
    # Small batches: on an 8 GB machine, batches of 64 long texts make the GPU swap.
    emb = model.encode(texts, batch_size=16, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    emb = np.concatenate([np.zeros((1, emb.shape[1]), dtype=np.float32), emb.astype(np.float32)])
    np.save(path, emb)
    return emb


def similarity_spread(emb: np.ndarray, known: np.ndarray, pairs: int = 20000, seed: int = 0) -> float:
    """Standard deviation of the text similarity between random pairs of known items (a boolean mask).
    Encoders spread similarities very differently (MiniLM 0.11, e5 0.024 on Beauty); the scores add
    the similarity times a learned weight, so how much a given weight does depends on this spread."""
    ids = np.flatnonzero(known)
    rng = np.random.default_rng(seed)
    i, j = rng.choice(ids, pairs), rng.choice(ids, pairs)
    return float((emb[i] * emb[j]).sum(1).std())


def matched_scale(name: str, encoder: str, known: np.ndarray, reference: float = 10.0) -> float:
    """Starting weight of the text similarity for encoder that gives its text the same pull as the
    reference weight gives the default encoder's on this dataset: reference times the ratio of their
    similarity spreads over the known items."""
    spread = similarity_spread(item_embeddings(name, encoder), known)
    return reference * similarity_spread(item_embeddings(name, ENCODER), known) / spread


def centred(emb: np.ndarray, known: np.ndarray) -> np.ndarray:
    """emb with the mean vector of the known items (a boolean mask over item ids) subtracted and every
    item renormalized. Encoders differ in how alike they make all items: with e5, two unrelated items
    have a cosine of 0.8, with MiniLM 0.25. Centring puts their similarities on one scale, unrelated
    items near 0, which the trained scale of the text similarity needs. Only items known at training
    time set the mean, so nothing about later items is used."""
    out = emb - emb[known].mean(0)
    out[0] = 0.0  # padding
    out[1:] /= np.linalg.norm(out[1:], axis=1, keepdims=True)
    return out.astype(np.float32)


def history_query(text_emb: torch.Tensor, hist: torch.Tensor, lengths: torch.Tensor, decay: float = 1.0) -> torch.Tensor:
    """Unit vectors [B, dim] that describe right-padded histories [B, L] by the text of their items.

    Each item's text vector is weighted by decay to the power of its age, 0 for the most recent
    item, so a decay below 1 makes the query follow what the user looked at last. With decay 1 it
    is the plain mean of the history.
    """
    vectors = text_emb[hist]  # padding rows are zero, so they drop out of the sum
    if decay != 1.0:
        age = (lengths.unsqueeze(1) - 1 - torch.arange(hist.shape[1], device=hist.device)).clamp(min=0)
        vectors = vectors * (decay ** age).unsqueeze(-1)
    return F.normalize(vectors.sum(1), dim=-1)


def nearest_similarity(text_emb: torch.Tensor, hist: torch.Tensor, lengths: torch.Tensor, k: int) -> torch.Tensor:
    """[B, num_rows]: every item's largest text similarity to one of the k most recent history items.

    Where the mean of a history describes a taste, this finds the items that are close to one
    particular thing the user just looked at.
    """
    position = (lengths.unsqueeze(1) - 1 - torch.arange(k, device=hist.device)).clamp(min=0)  # a short history repeats its first item
    return (text_emb[hist.gather(1, position)] @ text_emb.T).max(1).values
