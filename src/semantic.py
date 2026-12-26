"""Shared CLIP-space adapter. All labels are derived from training text only."""
import hashlib
import json
from pathlib import Path

import numpy as np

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


def load_bank(directory, digest, size, smoke=False):
    """Build signed targets by training row ID. The smoke batch uses the prefix."""
    directory = Path(directory)
    report = json.loads((directory / "fidf.json").read_bytes())
    n, k = report["captions"], report["directions"]
    if report["text_sha256"] != digest or size > n or (size != n and not smoke):
        raise ValueError("F_IDF caption order or train split mismatch")
    path = directory / "fidf.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("F_IDF checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        axes = torch.from_numpy(data["axes"])
        rows, cols, signs = data["rows"], data["columns"], data["signs"]
    if (axes.shape != (k, 512) or not k or not torch.isfinite(axes).all()
            or not torch.allclose(axes.norm(dim=1), torch.ones(k), atol=1e-5)
            or not (rows.shape == cols.shape == signs.shape) or not len(rows)
            or rows.min() < 0 or rows.max() >= n or cols.min() < 0 or cols.max() >= k
            or not (np.abs(signs) == 1).all()):
        raise ValueError("Invalid F_IDF directions or labels")
    values = np.zeros((size, k), dtype=np.int8)
    take = rows < size
    values[rows[take], cols[take]] = signs[take]
    return torch.from_numpy(values), axes


@torch.no_grad()
def clip_text(encoder, texts, device):
    import clip
    size = 256 if torch.device(device).type == "cuda" else 32
    chunks = []
    for start in range(0, len(texts), size):
        tokens = clip.tokenize(texts[start:start+size], truncate=True).to(device)
        chunks.append(encoder.encode_text(tokens).float())
    return F.normalize(torch.cat(chunks), dim=-1)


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
