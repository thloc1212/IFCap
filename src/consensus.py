"""Flickr30k caption memory and query-conditioned local linguistic attention."""
from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import pickle
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from fidf import TRAIN, tokenize

K = 64
LOCAL = 8
RADIUS = 2


def unit(x):
    return F.normalize(x.float(), dim=-1)


def build_index(records, *, readout=True):
    """Text-only. Each row votes once per word, but token order is preserved for attention."""
    texts = [s for _, s, _ in records]
    features = torch.stack([t for _, _, t in records])
    if len(texts) <= K or not torch.isfinite(features).all() or (features.float().norm(dim=1) == 0).any():
        raise ValueError("Invalid caption bank")
    docs = [tokenize(s) for s in texts]
    df = Counter(w for doc in docs for w in set(doc))
    vocab = sorted(df, key=lambda w: (df[w], w))
    ids = {w: j + 1 for j, w in enumerate(vocab)}
    # Store zero for padding. Pad-only rows are excluded from the candidate pool.
    seq = [tuple(ids[w] for w in d) for d in docs]
    groups = {}
    codes = [groups.setdefault(d, len(groups)) for d in seq]
    if len(groups) - int(() in groups) <= K:
        raise ValueError("Need more than 64 distinct nonempty texts")
    width = max(map(len, seq))
    def table(rows):
        return torch.tensor([list(row) + [0]*(width-len(row)) for row in rows], dtype=torch.int32)
    words = table(seq)
    sets = table([sorted(set(row)) for row in seq])
    idf = torch.tensor([0.] + [1 + math.log((len(texts)+1)/(df[w]+1)) for w in vocab])
    data = dict(texts=texts, nouns=[list(ns) for ns, _, _ in records],
                features=features, codes=torch.tensor(codes), seq=words, sets=sets, idf=idf)
    if not readout:
        return data

    # Frozen closed-form ridge readout. Multiple outputs share the same 512x512 solve.
    keep = torch.tensor([False] + [10 <= df[w] <= .1*len(texts) for w in vocab])
    lookup = keep.long().cumsum(0) * keep
    row, col = (lookup[sets.long()] > 0).nonzero(as_tuple=True)
    out_ids = lookup[sets[row, col].long()] - 1
    labels = torch.sparse_coo_tensor(torch.stack((out_ids, row)), torch.ones(len(row)),
                                     (int(keep.sum()), len(texts)))
    t = unit(features)
    gram = t.T @ t
    ridge = gram.trace() / t.size(1)
    rhs = torch.sparse.mm(labels, t).T
    linear = torch.linalg.solve(gram + ridge * torch.eye(t.size(1)), rhs)
    if not torch.isfinite(linear).all():
        raise ValueError("Invalid text readout")
    linear = F.pad(linear, (1, 0))
    return dict(data, lookup=lookup, linear=linear)


def load_index(cache, *, readout=True):
    """Local, regenerable cache. Never bundled with a model or published as a checkpoint."""
    with TRAIN.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    prefix = "consensus-v1-" if readout else "words-v1-"
    path = cache / (prefix + sha + ".pt")
    if not path.is_file():
        print("Building train-only F_IDF index on CPU...", flush=True)
        with TRAIN.open("rb") as f:
            records = pickle.load(f)
        if len(records) != 145000:
            raise ValueError("Expected 145000 train captions")
        data = build_index(records, readout=readout)
        data["sha"] = sha
        tmp = path.with_suffix(f".{os.getpid()}.part")
        torch.save(data, tmp)
        os.replace(tmp, path)
    else:
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if data["sha"] != sha or data["features"].shape != (145000, 512):
        raise ValueError("Unexpected cached training data")
    return data


def pairwise_fidf(sets, idf):
    """Exact weighted unigram F1. Local column IDs avoid a [B,K,vocabulary] tensor."""
    b, k, length = sets.shape
    values, perm = sets.reshape(b, -1).sort(dim=1)
    change = F.pad(values[:, 1:] != values[:, :-1], (1, 0), value=False)
    cols = torch.zeros_like(perm).scatter_(1, perm, change.cumsum(1)).view(b, k, length)
    w = idf[sets.long()]
    # Most neighborhoods have a few hundred distinct terms; do not allocate K*length columns.
    size = int(cols.max()) + 1
    encoded = w.new_zeros((b, k, size)).scatter_(2, cols, w.sqrt())
    mass = w.sum(2)
    overlap = torch.bmm(encoded, encoded.transpose(1, 2))
    return 2*overlap / (mass[:, :, None] + mass[:, None, :]).clamp_min(1e-8)


class Evidence(NamedTuple):
    base: torch.Tensor
    sentences: torch.Tensor
    words: torch.Tensor
    stats: torch.Tensor
    near: torch.Tensor
    local: torch.Tensor


class CaptionBank:
    def __init__(self, data, device):
        self.texts = data["texts"]
        self.nouns = data["nouns"]
        self.sha = data["sha"]
        for name in ("features", "codes", "seq", "sets", "idf"):
            setattr(self, name, data[name].to(device))
        if "linear" in data:
            self.lookup = data["lookup"].to(device)
            self.linear = data["linear"].to(device)
        self.normal = unit(self.features)
        self.empty = self.seq[:, 0].eq(0)
        self.lengths = self.seq.ne(0).sum(1)

    @torch.no_grad()
    def retrieve(self, q, exclude=None):
        scores = unit(q) @ self.normal.T
        scores.masked_fill_(self.empty[None], -torch.inf)
        if exclude is not None:
            # Also exclude case/punctuation variants of the target from BOTH branches.
            scores.masked_fill_(self.codes[exclude, None] == self.codes[None, :], -torch.inf)
        return scores.topk(K, dim=1).indices

    @torch.no_grad()
    def evidence(self, q, exclude=None):
        near = self.retrieve(q, exclude)
        sets = self.sets[near]
        pairs = pairwise_fidf(sets, self.idf)
        pairs.diagonal(dim1=1, dim2=2).zero_()
        support = pairs.sum(2)/(K-1)
        center = support.argmax(1)
        similarity = pairs[torch.arange(len(q), device=q.device), center]
        similarity.scatter_(1, center[:, None], 1.)
        # Stable sort retains CLIP order for equal overlaps. Reserve slot 0 for the center.
        ranks = similarity.scatter(1, center[:, None], 2.).argsort(dim=1, descending=True, stable=True)[:, :LOCAL]
        local = near.gather(1, ranks)
        tokens = self.seq[local][:, :, :int(self.lengths[local].max())].long()
        flat = sets.flatten(1).long()
        counts = q.new_zeros((len(q), len(self.idf)), dtype=torch.float32)
        counts.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float32))
        votes = counts.gather(1, tokens.flatten(1)).view_as(tokens)/K
        scores = unit(q) @ self.linear
        idx = self.lookup[tokens]
        readout = scores.gather(1, idx.flatten(1)).view_as(tokens)
        def expand(t):
            return t.gather(1, ranks).unsqueeze(-1).expand_as(tokens)
        stats = torch.stack((votes, readout, (idx > 0).float(), self.idf[tokens]/10,
                             expand(support), expand(similarity), expand(near == local[:, :1]).float()), dim=-1)
        stats.masked_fill_(tokens.eq(0).unsqueeze(-1), 0.)
        return Evidence(self.features[near[:, :5]].float(), self.normal[local], tokens, stats, near, local)


class WindowAttention(nn.Module):
    """Each token sees only valid words up to two positions away in its own caption."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)

    def forward(self, x, valid):
        n, length, width = x.shape
        pos = torch.arange(length, device=x.device)
        window = (pos[:, None] - pos[None, :]).abs() <= RADIUS
        mask = window[None, None] & valid[:, None, None, :]
        # A fully padded query will be discarded. Allow its diagonal to avoid empty softmax.
        mask = mask | torch.eye(length, device=x.device, dtype=torch.bool)[None, None]
        projected = self.qkv(self.pre(x)).view(n, length, 3, self.heads, -1)
        q, k, v = projected.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(n, length, width)
        return (x + self.out(y)).masked_fill(~valid[..., None], 0.)


class LocalMapper(nn.Module):
    """Keep IFCap query and top five intact. Read local text only after base mapping."""
    def __init__(self, base, bank, output=768, width=128):
        super().__init__()
        self.base = base
        self.word = nn.Embedding(len(bank.idf), width, padding_idx=0)
        self.position = nn.Embedding(bank.seq.shape[1], width)
        self.stats = nn.Linear(7, width)
        self.context = nn.Linear(bank.features.size(1), width)
        self.window = WindowAttention(width, 4)
        self.key_norm = nn.LayerNorm(width)
        self.query = nn.Sequential(nn.LayerNorm(output), nn.Linear(output, width))
        self.image = nn.Linear(bank.features.size(1), width)
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.delta = nn.Sequential(nn.Linear(width, output), nn.LayerNorm(output))
        self.gate = nn.Linear(2*width, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.)
        self.register_buffer("signature", torch.tensor(list(bytes.fromhex(bank.sha)), dtype=torch.uint8))
        self.disabled = False

    def forward(self, q, evidence):
        base = self.base(q, evidence.base)
        if self.disabled:
            return base
        words = evidence.words
        b, k, length = words.shape
        valid = words.ne(0)
        pos = torch.arange(length, device=q.device)
        x = self.word(words) + self.position(pos) + self.stats(evidence.stats)
        x = x + self.context(evidence.sentences)[:, :, None, :]
        x = self.window(x.flatten(0, 1), valid.flatten(0, 1))
        memory = self.key_norm(x.view(b, k*length, -1))
        asks = self.query(base) + self.image(q * math.sqrt(q.size(-1)))[:, None]
        read, attn = self.cross(asks, memory, memory, key_padding_mask=~valid.flatten(1))
        gain = self.gate(torch.cat((asks, read), dim=-1)).float().sigmoid()
        self.last_gain = gain.detach().mean((1, 2))
        self.last_mass = attn.detach().float().view(b, base.size(1), k, length).sum(3).mean(1)
        # Measure residual gain relative to each prefix token. Never modify the image query.
        scale = base.detach().float().square().mean(-1, keepdim=True).sqrt()
        return base.float() + gain * scale * self.delta(read).float()
