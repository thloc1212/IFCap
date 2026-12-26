"""Train-text memory. No reference captions, image IDs or decoder outputs enter retrieval."""
from collections import Counter
import hashlib
import re

import torch
from torch import nn
import torch.nn.functional as F

from ClipCap import MultiHeadAttention

SCALES = (7, 64, 256, 1024)
SLOTS = 16
COLORS = set("white black red blue green yellow brown orange pink gray grey purple tan silver".split())
ACTIONS = set(("sitting standing walking running jumping playing riding holding looking wearing "
               "carrying throwing catching hitting kicking swinging climbing eating drinking "
               "reading driving pushing pulling talking watching using "
               "performing dancing singing cooking cutting taking serving flying "
               "crossing chasing feeding touching lifting petting").split())
SKIP = set("a an the his her their its some two three on in with at".split())
AUX = {"is", "are", "was", "were"}


def parse(text, nouns):
    """Ordered lexical patterns, not a semantic parser. Collapse duplicate hits per caption."""
    tokens = re.findall("[a-z]+", text.lower())
    words, pairs = set(tokens), set()
    for i, w in enumerate(tokens):
        if w in COLORS and i+1 < len(tokens) and tokens[i+1] in nouns:
            pairs.add((w, tokens[i+1]))
        if w not in ACTIONS:
            continue
        left = i-1
        if left >= 0 and tokens[left] in AUX:
            left -= 1
        if left >= 0 and tokens[left] in nouns:
            pairs.add((tokens[left], w))
        for obj in tokens[i+1:i+5]:
            if obj in SKIP or obj in COLORS:
                continue
            if obj in nouns:
                pairs.add((w, obj))
            break
    return words, pairs


def deduplicate(rows):
    unique = {}
    for nouns, text, vec in rows:
        unique.setdefault(" ".join(text.casefold().split()), (set(nouns), text, vec))
    return list(unique.values())


class Memory:
    def __init__(self, rows, device, min_df=5):
        rows = deduplicate(rows)
        if len(rows) <= SCALES[-1]:
            raise ValueError("Not enough distinct training captions for leave-one-out retrieval")
        self.texts = [s for _, s, _ in rows]
        self.nouns = [n for n, _, _ in rows]
        self.text = torch.stack([v for _, _, v in rows]).float().to(device)
        self.norm = F.normalize(self.text, dim=-1)
        if self.norm.is_cuda:
            self.norm = self.norm.half()
        parsed = [parse(s, n) for n, s, _ in rows]
        freq = Counter(pair for _, pairs in parsed for pair in pairs)
        self.pairs = sorted(p for p, count in freq.items() if count >= min_df)
        if not self.pairs:
            raise ValueError("No supported bindings in the training corpus")
        self.words = sorted({w for p in self.pairs for w in p})
        word_id = {w: i for i, w in enumerate(self.words)}
        self.offset = len(word_id)
        pair_id = {p: i + self.offset for i, p in enumerate(self.pairs)}
        self.ends = torch.tensor([[word_id[a], word_id[b]] for a, b in self.pairs], device=device)
        self.size = self.offset + len(pair_id)
        # Last column is a padding sink. Counts for words and edges share one index.
        sparse = [sorted([word_id[w] for w in ws if w in word_id] +
                         [pair_id[p] for p in ps if p in pair_id]) for ws, ps in parsed]
        width = max(map(len, sparse))
        table = torch.tensor([r + [self.size]*(width-len(r)) for r in sparse], dtype=torch.long)
        self.df = torch.bincount(table.flatten(), minlength=self.size+1).float().to(device)
        self.table = table.to(device)
        # The model's embedding order must match the rebuilt training index.
        self.signature = hashlib.sha256(repr(self.pairs).encode()).hexdigest()
        rank = torch.arange(1, SCALES[-1]+1, device=device, dtype=torch.float32).pow(-.75)
        self.weight = rank / rank.sum()

    @torch.no_grad()
    def retrieve(self, query, exclude=None):
        scores = F.normalize(query.float(), dim=-1).to(self.norm.dtype) @ self.norm.T
        if exclude is not None:
            scores.scatter_(1, exclude[:, None], -torch.inf)
        return scores.topk(SCALES[-1], dim=1).indices

    @torch.no_grad()
    def features(self, near, exclude=None):
        batch = len(near)
        hits = self.table[near]
        prior = self.df.expand(batch, -1)
        if exclude is not None:
            own = self.table[exclude]
            prior = prior.clone().scatter_add_(1, own, -torch.ones_like(own, dtype=torch.float32))
        prior = (prior + 1.) / (len(self.texts) - int(exclude is not None) + 2.)
        def count(ids, weights):
            return prior.new_zeros(prior.shape).scatter_add_(1, ids.flatten(1), weights.flatten(1))
        counts = [count(hits[:, :k], prior.new_ones(hits[:, :k].shape)) for k in SCALES[:-1]]
        rank = count(hits, self.weight[None, :, None].expand_as(hits))
        # Rank by both absolute support and enrichment. Dampen singleton tail hits.
        lift = torch.log1p(rank / prior)
        score = (rank * (1 + lift) * (1 + counts[-1].clamp(max=3)/3))[:, self.offset:self.size]
        values, ids = score.topk(min(SLOTS, len(self.pairs)), dim=1)
        ends = self.ends[ids]
        idx = torch.cat((ends, (ids+self.offset).unsqueeze(-1)), dim=2).flatten(1)
        # 3 concepts (left, right, joint) x 6 statistics.
        stats = [torch.log1p(a.gather(1, idx)) for a in counts]
        stats += [100*rank.gather(1, idx), lift.gather(1, idx), -prior.gather(1, idx).log()]
        features = torch.stack(stats, dim=-1).reshape(batch, -1, 18)
        return ends, features, values <= 0, ids

    def lookup(self, query, exclude=None):
        near = self.retrieve(query, exclude)
        ends, features, pad, ids = self.features(near, exclude)
        hard = []
        for neighbors in near[:, :7].tolist():
            counts = Counter(w for j in neighbors for w in self.nouns[j])
            hard.append([w for w in sorted(counts, key=lambda w: (-counts[w], w))
                         if counts[w] >= 3][:10])
        return (self.text[near[:, :5]], ends, features, pad), hard, ids


class BindingMapper(nn.Module):
    """Residual attention over ordered pairs on top of IFCap's five sentence inputs."""
    def __init__(self, base, embeddings, heads=8):
        super().__init__()
        self.base = base
        dim = embeddings.shape[1]
        self.register_buffer("words", embeddings.detach())
        self.left = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128))
        self.right = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128))
        self.stats = nn.Sequential(nn.Linear(18, 128), nn.GELU(), nn.LayerNorm(128))
        self.fusion = nn.Sequential(nn.Linear(512, dim), nn.GELU(), nn.LayerNorm(dim))
        self.norm = nn.LayerNorm(dim)
        self.read = MultiHeadAttention(dim, dim, heads)
        self.gain = nn.Parameter(torch.tensor(.1))

    def forward(self, q, memory):
        sentences, ends, features, pad = memory
        soft = self.base(q, sentences)
        a = self.left(self.words[ends[:, :, 0]])
        b = self.right(self.words[ends[:, :, 1]])
        tokens = self.fusion(torch.cat((a, b, a*b, self.stats(features)), dim=-1))
        # Zero sentinel allows abstention. Entirely empty rows return the base exactly.
        tokens = F.pad(tokens, (0, 0, 0, 1))
        update, _ = self.read(self.norm(soft), tokens, F.pad(pad, (0, 1), value=False))
        return soft + self.gain * update.masked_fill(pad.all(1)[:, None, None], 0)


@torch.no_grad()
def attach(model, tok, memory):
    ids = tok([" "+w for w in memory.words], add_special_tokens=False)["input_ids"]
    table = model.gpt.transformer.wte.weight
    vectors = torch.stack([table[row].mean(0) for row in ids])
    model.mapping_network = BindingMapper(model.mapping_network, vectors)
    model.register_buffer("binding_signature", torch.tensor(list(bytes.fromhex(memory.signature)),
                                                            dtype=torch.uint8))
