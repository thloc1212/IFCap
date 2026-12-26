"""Shared CLIP-space adapter. All labels are derived from training text only."""
from collections import defaultdict
import re

import torch
from torch import nn
import torch.nn.functional as F

from utils import noise_injection


class SemanticAdapter(nn.Module):
    """Bound the residual relative to the unit CLIP query, including at inference."""
    def __init__(self, width=512):
        super().__init__()
        self.delta = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                   nn.GELU(), nn.Linear(2 * width, width))
        self.gate = nn.Parameter(torch.tensor(0.0))

    def gain(self):
        return 0.2 * self.gate.sigmoid()

    def forward(self, x):
        x = F.normalize(x.float(), dim=-1)
        update = F.normalize(self.delta(x).float(), dim=-1)
        return F.normalize(x + self.gain() * update, dim=-1)


def contrasts():
    """Conservative phrase-level alternatives, not labels for image absence."""
    for a, b in (("dog", "cat"), ("horse", "cow"), ("guitar", "violin"),
                 ("bike", "motorcycle"), ("skateboard", "snowboard"),
                 ("car", "bus"), ("beach", "street"), ("grass", "snow"),
                 ("football", "basketball"), ("tennis", "baseball"),
                 ("helmet", "hat"), ("shirt", "jacket"), ("boat", "train"),
                 ("chair", "bench"), ("ball", "frisbee")):
        yield "object", a, b
    for noun in "shirt jacket coat dress hat helmet pants shorts ball car bike dog".split():
        for a, b in (("red", "blue"), ("black", "white"), ("green", "yellow"),
                     ("pink", "orange"), ("brown", "gray")):
            yield "color", a + " " + noun, b + " " + noun
    for noun in "people men women girls boys children dogs horses players".split():
        yield "count", "two " + noun, "three " + noun
    for a, b in (("walking", "running"), ("sitting", "standing"),
                 ("throwing", "catching"), ("jumping", "climbing"),
                 ("eating", "drinking"), ("pushing", "pulling"),
                 ("kicking a ball", "holding a ball"),
                 ("playing guitar", "playing drums")):
        yield "action", a, b
    for actor, target in (("dog", "man"), ("boy", "dog"), ("girl", "dog"),
                          ("man", "woman"), ("girl", "boy")):
        yield "relation", f"{actor} chasing a {target}", f"{target} chasing a {actor}"
    for noun in "car building fence tree wall house table".split():
        yield "relation", "in front of a " + noun, "behind a " + noun
    yield "relation", "on the left", "on the right"


PAIRS = tuple(contrasts())
PHRASES = defaultdict(list)
for index, (_, left, right) in enumerate(PAIRS):
    PHRASES[left].append((index, 1))
    PHRASES[right].append((index, -1))
LENGTHS = sorted({len(p.split()) for p in PHRASES})


def labels(texts):
    """+1/-1 are opposite phrases. Ignore absent or conflicting evidence."""
    values = torch.zeros(len(texts), len(PAIRS), dtype=torch.int8)
    array = values.numpy()
    for i, text in enumerate(texts):
        words = re.findall(r"[a-z]+", text.lower())
        found = set()
        for length in LENGTHS:
            for j in range(len(words) - length + 1):
                phrase = " ".join(words[j:j + length])
                if phrase in PHRASES:
                    found.update(PHRASES[phrase])
        for k, sign in found:
            if (k, -sign) not in found:
                array[i, k] = sign
    return values


@torch.no_grad()
def clip_text(encoder, texts, device):
    import clip
    size = 256 if torch.device(device).type == "cuda" else 32
    chunks = []
    for start in range(0, len(texts), size):
        tokens = clip.tokenize(texts[start:start+size], truncate=True).to(device)
        chunks.append(encoder.encode_text(tokens).float())
    return F.normalize(torch.cat(chunks), dim=-1)


def directions(encoder, device):
    phrases = ["a photo of " + p for _, a, b in PAIRS for p in (a, b)]
    v = clip_text(encoder, phrases, device)
    diff = v[::2] - v[1::2]
    if not torch.isfinite(diff).all() or (diff.norm(dim=-1) < 1e-6).any():
        raise ValueError("Invalid CLIP contrast directions")
    return F.normalize(diff, dim=-1)


def semantic_loss(a, b, targets, axes, margin):
    """Penalize the weaker of two independent views per signed direction."""
    weak = torch.minimum((a @ axes.T) * targets, (b @ axes.T) * targets)
    valid = targets.ne(0)
    loss = (F.relu(margin - weak) * valid).sum() / valid.sum().clamp_min(1)
    return loss, (weak > 0).sum(), valid.sum()


def train_views(adapter, x, targets, axes, variance, margin):
    # The original isotropic Gaussian is unchanged. Only view A enters IFCap.
    a = noise_injection(x, variance, x.device)
    b = noise_injection(x, variance, x.device)
    u, v = adapter(torch.cat((a, b))).chunk(2)
    loss, hits, count = semantic_loss(u, v, targets, axes, margin)
    return u, loss, hits, count


def retrieval_recall(images, texts, owner):
    """Image-to-text retrieval against a fixed pool of reference vectors."""
    top = (images @ texts.T).topk(min(5, len(texts)), dim=1).indices
    match = owner[top] == torch.arange(len(images), device=images.device)[:, None]
    return {f"R@{k}": round(100 * match[:, :k].any(1).float().mean().item(), 4)
            for k in (1, 5)}
