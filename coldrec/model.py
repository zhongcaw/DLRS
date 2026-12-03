"""SASRec with a pluggable item tower.

The sequence encoder follows the SASRecTransformer in "Sequential Modeling for
Recommendations.ipynb" (pre-norm Transformer encoder, causal mask, dot-product scoring
against the item vectors), with two changes: sequences are right-padded so the causal mask
alone keeps padding out of every real position's context, and there are two training
losses, next item at every position and next day at the last position.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .text import history_query, nearest_similarity

TOWERS = ("id", "text", "sum", "gate", "threshold")


class ItemTower(nn.Module):
    """Embeds the whole catalog: row i of forward() is the vector v_i (row 0 is padding).

      id         v = e                                   (standard SASRec)
      text       v = g(c)
      sum        v = g(c) + q(n) + (e if n >= min_count else e_new)
      gate       v = alpha * e + (1 - alpha) * g(c),  alpha = sigmoid(u.g(c) + a log(1 + n) + b)
      threshold  v = e if n >= threshold else g(c)

    e is the ID embedding, c the frozen text vector, n the item's number of training
    interactions, g an MLP adapter, e_new a vector shared by all items without a usable ID,
    and q a learned vector per count range (0, 1, 2-3, 4-7, ...). In sum, ID dropout hides
    an item's ID for a training step but keeps its count. gate and threshold are the forms
    first tried; in them an item with n = 0, or one hit by ID dropout, uses e_new in place
    of e and n = 0.

    forward(counts) embeds the catalog as it stood at another time, with those counts as n.
    id_counts, which defaults to counts, decides which items have a usable ID (sum only):
    it is smaller than counts when the IDs of the most recent items were never trained.
    """

    COUNT_RANGES = 12  # 0, 1, 2-3, 4-7, ..., 1024 and more

    def __init__(self, kind, counts, dim, text_emb=None, id_dropout=0.0, threshold=5, min_count=1, adapter_hidden=256):
        super().__init__()
        assert kind in TOWERS, kind
        assert kind != "id" or id_dropout == 0.0, "ID dropout needs a text path to fall back on"
        self.kind, self.id_dropout, self.threshold, self.min_count = kind, id_dropout, threshold, min_count
        self.register_buffer("counts", torch.as_tensor(counts, dtype=torch.float32))
        self.register_buffer("id_counts", self.counts.clone())
        not_pad = torch.ones(len(counts), 1)
        not_pad[0] = 0.0
        self.register_buffer("not_pad", not_pad)
        if kind != "text":
            self.id_emb = nn.Embedding(len(counts), dim)
            nn.init.normal_(self.id_emb.weight, std=0.02)
            self.mask_emb = nn.Parameter(torch.randn(dim) * 0.02)  # e_new
        if kind == "sum":
            self.count_emb = nn.Embedding(self.COUNT_RANGES, dim)  # q
            nn.init.zeros_(self.count_emb.weight)
        if kind != "id":
            self.register_buffer("text_emb", torch.as_tensor(text_emb, dtype=torch.float32))
            self.adapter = nn.Sequential(
                nn.Linear(self.text_emb.shape[1], adapter_hidden), nn.GELU(), nn.Linear(adapter_hidden, dim)
            )
            nn.init.normal_(self.adapter[-1].weight, std=0.02)  # start on the ID embeddings' scale
            nn.init.zeros_(self.adapter[-1].bias)
        if kind == "gate":
            self.gate_text = nn.Linear(dim, 1)  # u and b
            self.gate_count = nn.Parameter(torch.zeros(()))  # a

    def _alpha(self, g, n):
        """Weight on the ID embedding, [num_rows]."""
        if self.kind == "gate":
            return torch.sigmoid(self.gate_text(g).squeeze(-1) + self.gate_count * torch.log1p(n))
        return (n >= self.threshold).float()

    def forward(self, counts=None, id_counts=None):
        if self.kind == "id":
            return self.id_emb.weight * self.not_pad
        g = self.adapter(self.text_emb)
        if self.kind == "text":
            return g * self.not_pad
        n = self.counts if counts is None else counts
        if self.kind == "sum":
            if id_counts is None:
                id_counts = self.id_counts if counts is None else counts
            has_id = id_counts >= max(self.min_count, 1)
            if self.training and self.id_dropout > 0:
                has_id = has_id & (torch.rand_like(n) >= self.id_dropout)
            count_range = torch.log2(n.clamp(min=0.5)).floor().long().add(1).clamp(max=self.COUNT_RANGES - 1)
            e = torch.where(has_id.unsqueeze(-1), self.id_emb.weight, self.mask_emb)
            return (g + self.count_emb(count_range) + e) * self.not_pad
        if self.training and self.id_dropout > 0:
            n = n.masked_fill(torch.rand_like(n) < self.id_dropout, 0.0)
        e = torch.where((n == 0).unsqueeze(-1), self.mask_emb, self.id_emb.weight)
        alpha = self._alpha(g, n).unsqueeze(-1)
        return (alpha * e + (1 - alpha) * g) * self.not_pad

    @torch.no_grad()
    def alpha(self):
        """The gate value of every item as used at inference (gate and threshold towers)."""
        return self._alpha(self.adapter(self.text_emb), self.counts)


class SASRec(nn.Module):
    """text_skip adds the text nearest-neighbour baseline to the scores, with a learned scale: the
    cosine similarity between the mean text vector of the history and each item's text vector.
    With text_decay below 1 that mean weights an item by text_decay to the power of its age, and
    text_nearest = k averages it with each item's largest similarity to one of the k most recent
    history items.
    text_query lets the sequence model move that query: its last state, mapped into the text space,
    is added to the mean text vector. text_attention lets it choose the history items the query is
    made of instead: the last state attends over the history positions, with a learned bias per
    step of age that starts at log(text_decay), so that training starts from the fixed weights.
    encoder=False replaces the Transformer by one learned vector shared by all users, to measure
    what the sequence model contributes.

    shrink multiplies the trained part of the scores, everything but the text similarity, when
    items are ranked with score(). It is not trained: the training loop picks it on validation.

    text_mix combines the two parts as a mixture instead of a sum: each becomes a distribution
    over the candidates, and a gate computed from the user's state weighs the two,
    p(i) = gate * softmax(text similarity)_i + (1 - gate) * softmax(trained scores)_i.
    In a sum, a strong prior on popular items pushes a close text match down for every user; in a
    mixture the text match keeps its place whenever the text distribution is confident.
    """

    def __init__(self, tower, dim=64, max_len=50, n_layers=2, n_heads=2, dropout=0.5, text_skip=False,
                 text_query=False, encoder=True, text_mix=False, text_decay=1.0, text_nearest=0, text_attention=False,
                 text_scale=10.0):
        super().__init__()
        self.text_decay, self.text_nearest = text_decay, text_nearest
        assert text_skip or not text_attention, "text_attention weighs the history in the query of the text skip path"
        self.attn_age = nn.Parameter(torch.tensor(math.log(text_decay))) if text_attention else None
        self.attn_query = nn.Linear(dim, dim, bias=False) if text_attention else None
        self.attn_key = nn.Linear(dim, dim, bias=False) if text_attention else None
        if text_attention:
            nn.init.zeros_(self.attn_query.weight)  # attention starts from the age bias alone
        assert text_skip or not text_query, "text_query moves the query of the text skip path"
        assert text_skip or not text_mix, "text_mix combines the trained scores with the text skip path"
        self.tower = tower
        self.shrink = 1.0
        self.text_scale = nn.Parameter(torch.tensor(float(text_scale))) if text_skip else None
        self.text_query = nn.Linear(dim, tower.text_emb.shape[1], bias=False) if text_query else None
        if text_query:
            nn.init.zeros_(self.text_query.weight)  # start from the plain mean
        self.shared_state = None if encoder else nn.Parameter(torch.randn(dim) * 0.02)
        self.mix_gate = nn.Linear(dim, 1) if text_mix else None
        if text_mix:
            nn.init.zeros_(self.mix_gate.weight)  # start with equal weight on the two distributions
            nn.init.zeros_(self.mix_gate.bias)
        self.pos_emb = nn.Embedding(max_len, dim)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.emb_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False
        )
        # True above the diagonal: a position cannot attend to later positions.
        self.register_buffer("causal_mask", torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), 1))
        # Training candidates: items that exist in the training data.
        self.register_buffer("candidates", tower.counts > 0)
        candidate_ids = torch.nonzero(self.candidates).squeeze(1)
        candidate_pos = torch.zeros(len(tower.counts), dtype=torch.long)
        candidate_pos[candidate_ids] = torch.arange(len(candidate_ids))
        self.register_buffer("candidate_ids", candidate_ids)
        self.register_buffer("candidate_pos", candidate_pos)  # item id -> column of the training logits

    def encode(self, seq, items):
        """seq: [B, L] right-padded item ids; items: [num_rows, dim]. Returns [B, L, dim]."""
        length = seq.shape[1]
        if self.shared_state is not None:
            return self.shared_state.expand(len(seq), length, -1)
        x = self.emb_dropout(items[seq] + self.pos_emb.weight[:length])
        return self.encoder(x, mask=self.causal_mask[:length, :length])

    def _last_scores(self, hist, lengths, items, shrink=1.0, candidates=None):
        """Scores of every item from the state after the last history item; [B, num_rows].

        With text_mix they are log-probabilities over the candidates ([num_rows] mask, default:
        every item but padding).
        """
        h = self.encode(hist, items)
        last = h[torch.arange(len(hist), device=hist.device), lengths - 1]
        scores = shrink * (last @ items.T)
        if self.text_scale is None:
            return scores
        if self.attn_age is None:
            query = history_query(self.tower.text_emb, hist, lengths, self.text_decay)
        else:
            age = (lengths.unsqueeze(1) - 1 - torch.arange(hist.shape[1], device=hist.device)).float()
            match = (self.attn_query(last).unsqueeze(1) * self.attn_key(h)).sum(-1) / math.sqrt(h.shape[-1])
            logits = (self.attn_age * age.clamp(min=0) + match).masked_fill(age < 0, float("-inf"))  # no padding
            query = F.normalize((logits.softmax(-1).unsqueeze(-1) * self.tower.text_emb[hist]).sum(1), dim=-1)
        if self.text_query is not None:
            query = F.normalize(query + self.text_query(last), dim=-1)
        similarity = query @ self.tower.text_emb.T
        if self.text_nearest:  # the mean of the two similarities, so that the text path keeps its scale
            similarity = (similarity + nearest_similarity(self.tower.text_emb, hist, lengths, self.text_nearest)) / 2
        text = self.text_scale * similarity
        if self.mix_gate is None:
            return scores + text
        if candidates is None:
            candidates = self.tower.not_pad.squeeze(1) > 0
        # A large finite penalty, not -inf: the log of a sum of two zeros has no usable gradient.
        out = (~candidates) * -1e9
        gate = self.mix_gate(last)
        return torch.logaddexp(
            F.logsigmoid(gate) + F.log_softmax(text + out, dim=-1),
            F.logsigmoid(-gate) + F.log_softmax(scores + out, dim=-1),
        )

    def loss(self, inp, tgt):
        """Softmax cross-entropy of the next item at every non-padding position."""
        assert self.text_scale is None, "the text skip path is implemented for the next-day loss only"
        items = self.tower()
        h = self.encode(inp, items)
        valid = tgt > 0
        logits = h[valid] @ items[self.candidate_ids].T
        return F.cross_entropy(logits, self.candidate_pos[tgt[valid]])

    def next_day_loss(self, hist, lengths, targets, counts=None, candidates=None):
        """Cross-entropy of the items the user interacts with next, given the history.

        hist: [B, L] right-padded, lengths: [B], targets: [B, T] zero-padded. counts and
        candidates ([num_rows] each) describe the catalog the batch is trained against;
        by default it is the catalog at the end of the training period.
        """
        candidates = self.candidates if candidates is None else candidates
        logits = self._last_scores(hist, lengths, self.tower(counts), candidates=candidates)
        logits = logits.masked_fill(~candidates, float("-inf"))
        log_prob = F.log_softmax(logits, dim=-1).gather(1, targets)
        return -log_prob[targets > 0].mean()

    @torch.no_grad()
    def score(self, hist, lengths):
        """Scores of every item after each history; hist: [B, L], lengths: [B] (all >= 1)."""
        return self._last_scores(hist, lengths, self.tower(), self.shrink)
