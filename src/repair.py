"""Recover a CLIP query from noisy retrieval before the IFCap mapper."""
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from consensus import CaptionBank, WindowAttention, unit

LOCAL = 12
MASK = .20
RECONSTRUCTION = .10
VERIFICATION = .05


class RepairEvidence(NamedTuple):
    base: torch.Tensor
    near: torch.Tensor
    words: torch.Tensor
    stats: torch.Tensor
    weights: torch.Tensor


def context_features(tokens, idf, cosines, hide=0.):
    """Estimate support for each candidate word from *other* captions.

    The context similarity is F_IDF after removing the word in question
    from both captions. Merely repeating that word cannot create agreement.
    """
    b, k, length = tokens.shape
    # Index the union of retrieved words separately for each example.
    values, order = tokens.flatten(1).sort(dim=1)
    groups = F.pad(values[:, 1:].ne(values[:, :-1]).long().cumsum(1), (1, 0))
    cols = torch.empty_like(order).scatter_(1, order, groups).view_as(tokens)
    size = int(groups.max()) + 1
    if hide:
        # The same type disappears throughout the neighborhood, including its
        # IDF weight and votes. Keep at least one visible token per example.
        remove = torch.rand((b, size), device=tokens.device) < hide
        valid = tokens[:, :LOCAL].ne(0).flatten(1)
        removed = remove.gather(1, cols[:, :LOCAL].flatten(1))
        remove[(valid & ~removed).sum(1) == 0] = False
        tokens = tokens.masked_fill(remove.gather(1, cols.flatten(1)).view_as(tokens), 0)
    weights = idf[tokens]
    table = weights.new_zeros((b, k, size)).scatter_(2, cols, weights)
    mass = table.sum(2)
    encoded = table.sqrt()
    shared = torch.bmm(encoded[:, :LOCAL], encoded.transpose(1, 2))
    # Binary term frequency: any number of occurrences casts one vote.
    indices = cols[:, :LOCAL].flatten(1)[:, None].expand(-1, k, -1)
    present = table.gather(2, indices).transpose(1, 2).reshape(b, LOCAL, length, k).gt(0)
    own = weights[:, :LOCAL, :, None]
    denom = mass[:, :LOCAL, None, None] + mass[:, None, None, :] - own * (1 + present.float())
    overlap = (shared[:, :, None, :] - own * present).clamp_min(0.)
    affinity = (2 * overlap / denom.clamp_min(1.)).clamp_max(1.)
    other = ~torch.eye(LOCAL, k, device=tokens.device, dtype=torch.bool)[None, :, None]
    affinity = affinity * other
    support = (affinity * present).sum(-1)
    absent = (affinity * ~present).sum(-1)
    votes = (present & other).float().sum(-1)
    # Absence in a similar context is evidence for the learner, not a label.
    scores = cosines[:, :LOCAL, None].expand_as(votes)
    stats = torch.stack((own.squeeze(-1)/10, votes/(k-1), support/(k-1), absent/(k-1),
                         support/(support+absent).clamp_min(1e-6), scores), dim=-1)
    words = tokens[:, :LOCAL]
    return words, stats.masked_fill(words.eq(0)[..., None], 0.), weights[:, :LOCAL]


class RepairBank(CaptionBank):
    @torch.no_grad()
    def evidence(self, q, exclude=None):
        near = self.retrieve(q, exclude)
        tokens = self.seq[near][:, :, :int(self.lengths[near].max())].long()
        cosines = (unit(q)[:, None, :] * self.normal[near]).sum(-1)
        words, stats, weights = context_features(tokens, self.idf, cosines,
                                                 MASK if exclude is not None else 0.)
        return RepairEvidence(self.features[near[:, :5]].float(), near, words, stats, weights)


class RepairMapper(nn.Module):
    """One joint model. The clean target is available only inside auxiliary()."""
    def __init__(self, base, bank, width=128):
        super().__init__()
        self.base = base
        dim = bank.normal.size(1)
        self.word = nn.Embedding(len(bank.idf), width, padding_idx=0)
        self.position = nn.Embedding(bank.seq.size(1), width)
        self.features = nn.Linear(6, width)
        self.window = WindowAttention(width, 4)
        self.query = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.verify = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                    nn.GELU(), nn.Linear(width, 1))
        self.restore = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim),
                                     nn.GELU(), nn.Linear(dim, dim))
        self.gate = nn.Linear(2 * width, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.)
        self.register_buffer("center", bank.normal.mean(0))
        self.register_buffer("signature", torch.tensor(list(bytes.fromhex(bank.sha)), dtype=torch.uint8))
        self.disabled = False

    def forward(self, q, memory):
        if self.disabled:
            return self.base(q, memory.base)
        words = memory.words
        b, k, length = words.shape
        visible = words.ne(0)
        h = self.word(words) + self.position(torch.arange(length, device=q.device))
        h = h + self.features(memory.stats)
        h = self.window(h.flatten(0, 1), visible.flatten(0, 1)).view(b, k, length, -1)
        query = self.query(q.float())
        logits = self.verify(h + query[:, None, None, :]).squeeze(-1).float()
        # The query can influence which words are retained, but there is no
        # direct query-to-vector shortcut in the reconstruction head.
        weights = logits.sigmoid() * memory.weights
        prob = weights / weights.sum((1, 2), keepdim=True).clamp_min(1e-6)
        pooled = (prob[..., None] * h.float()).sum((1, 2))
        direction = unit(self.restore(pooled))
        gain = .5 * self.gate(torch.cat((query, pooled), dim=-1)).float().sigmoid()
        repaired = unit(q + gain * direction)
        if self.training:
            self.logits, self.direction = logits, direction
        self.last_gain = gain.detach().squeeze(1)
        self.last_cos = (unit(q) * repaired).sum(1).detach()
        self.last_mass = prob.detach().sum(-1)
        return self.base(repaired, memory.base)

    def auxiliary(self, memory, target_sets, clean):
        # Only the train step calls this, after forward() has constructed the query.
        target = memory.words[..., None].eq(target_sets[:, None, None, :]).any(-1)
        bce = F.binary_cross_entropy_with_logits(self.logits, target.float(), reduction="none")
        mass = memory.weights.sum((1, 2)).clamp_min(1.)
        verify = ((bce * memory.weights).sum((1, 2)) / mass).mean()
        recover = (1 - (self.direction * unit(clean - self.center)).sum(1)).mean()
        return recover, verify
