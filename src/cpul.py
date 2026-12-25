"""Cross-prompt utility on frozen IFCap. All inference inputs are reference-free."""
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import pickle

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from utils import compose_discrete_prompts

TRAIN = Path("annotations/flickr30k/flickr30k_texts_features_ViT-B32.pickle")
K = 5
MAX_ENTITIES = 5
# Scale small changes in mean token NLL to useful regression targets.
SCALE = 10.


@dataclass(frozen=True)
class Entity:
    name: str
    support: tuple  # membership in each retrieved caption, in retrieval order


def candidates(neighbors):
    """Use the release's pre-extracted, lemmatized nouns (unique per caption)."""
    if len(neighbors) < K:
        raise ValueError("Expected at least five neighbors")
    positions = defaultdict(set)
    for pos, nouns in enumerate(neighbors):
        for name in nouns:
            if name.strip():
                positions[name].add(pos)
    order = sorted(positions, key=lambda name: (len(positions[name]), name), reverse=True)
    return [Entity(name, tuple(i in positions[name] for i in range(len(neighbors))))
            for name in order]


def training_pool(rows, retrieval):
    # Retain the original retrieval order and K. Discard contaminated examples
    # instead of padding them with an unrelated or repeated neighbor.
    lookup = {caption.strip(): i for i, (_, caption, _) in enumerate(rows)}
    normalized = {key: " ".join(key.casefold().split()) for key in lookup}
    pool = []
    for caption, idx in lookup.items():
        keys = [s.strip() for s in retrieval[caption][:K]]
        if len(keys) != K or any(normalized[key] == normalized[caption] for key in keys):
            continue
        indices = [lookup[key] for key in keys]
        if any(rows[i][0] for i in indices):
            pool.append((idx, indices))
    return pool


@torch.no_grad()
def encode_names(names, encoder, device):
    import clip
    vectors = []
    for start in range(0, len(names), 256):
        prompts = ["a photo of a " + n for n in names[start:start+256]]
        tokens = clip.tokenize(prompts, truncate=True).to(device)
        vectors.append(F.normalize(encoder.encode_text(tokens).float(), dim=-1))
    return torch.cat(vectors)


def features(query, soft, retrieved, attention, entity, support):
    """Batch of candidate entities. Only the first five neighbors enter fusion."""
    mask = support[:, :K].float()
    sim = (F.normalize(retrieved.float(), dim=-1) * query[:, None]).sum(-1)
    mass = (mask * attention).sum(1)
    similarity = (mask * sim).sum(1) / mask.sum(1).clamp_min(1)
    scalars = torch.stack([support.float().mean(1), mask.mean(1), mass,
                           (query * entity).sum(1), similarity, sim.mean(1)], dim=1)
    return torch.cat([query, entity, F.normalize(soft.mean(1), dim=-1), scalars], dim=1)


class UtilityPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(512 + 512 + 768 + 6, 256), nn.LayerNorm(256),
                                   nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 64), nn.GELU())
        self.head = nn.Linear(64, 2)

    def forward(self, x):
        return self.head(self.trunk(x)) / SCALE


def objective(pred, target):
    utility, interaction = F.smooth_l1_loss(pred * SCALE, target * SCALE,
                                             reduction="none").mean(0)
    return utility + 0.5 * interaction


def select(items, scores, threshold):
    """Threshold on predicted utility WITH soft evidence. Keep stable prompt order."""
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite CPUL scores")
    utility = scores[:, 0].tolist()
    keep = sorted((i for i, u in enumerate(utility) if u > threshold),
                  key=utility.__getitem__, reverse=True)[:MAX_ENTITIES]
    return [items[i].name for i in sorted(keep)]


def calibrate(groups, scores):
    """Match the validation prompt budget of Flickr30k IFCap, globally.

    Only retrieved nouns and predictions are used. No caption references.
    """
    budget = sum(sum(item.support) >= 3 for group in groups.values() for item in group)
    ranked = sorted((v for pred in scores.values()
                     for v in sorted(pred[:, 0].tolist(), reverse=True)[:MAX_ENTITIES]),
                    reverse=True)
    if not ranked or not budget or not all(map(math.isfinite, ranked)):
        raise ValueError("Invalid validation utilities or budget")
    if budget >= len(ranked):
        return ranked[-1] - 1e-6
    return (ranked[budget-1] + ranked[budget]) / 2


def caption_nll(model, soft, prompts, captions):
    """Teacher forcing, right padding. Only project hidden states predicting caption tokens."""
    tokens = [torch.cat((p, y)) for p, y in zip(prompts, captions)]
    ids = pad_sequence(tokens, batch_first=True).to(soft.device)
    embeddings = torch.cat((soft, model.word_embed(ids)), dim=1)
    # Causal attention cannot see trailing padding. Position t-1 predicts token t.
    hidden = model.gpt.transformer(inputs_embeds=embeddings, use_cache=False).last_hidden_state
    targets = pad_sequence([F.pad(y, (len(p), 0), value=-100)
                            for p, y in zip(prompts, captions)],
                           batch_first=True, padding_value=-100).to(soft.device)
    valid = targets.ne(-100)
    logits = model.gpt.lm_head(hidden[:, soft.shape[1]-1:-1][valid])
    losses = F.cross_entropy(logits.float(), targets[valid], reduction="none")
    per_token = losses.new_zeros(targets.shape).masked_scatter_(valid, losses)
    return per_token.sum(1) / valid.sum(1)


@torch.no_grad()
def counterfactual(model, tokenizer, query, retrieved, chosen, context, captions, entity_vectors):
    """Return one feature row and two targets per example. No decoder gradients."""
    model.eval()
    support = torch.tensor([item.support for item in chosen], device=query.device)
    soft, attention = model.mapping_network(query, retrieved, return_attention=True)
    removed = model.mapping_network(query, retrieved, retrieval_mask=support[:, :K])
    x = features(query, soft, retrieved, attention, entity_vectors, support)
    plus, minus = [], []
    for item, names in zip(chosen, context):
        if item.name in names:
            raise ValueError("Duplicate intervention")
        plus.append(compose_discrete_prompts(tokenizer, [*names, item.name]))
        minus.append(compose_discrete_prompts(tokenizer, names))
    # All four use the very same q, retrieval, target tokens and other nouns.
    both = torch.cat([soft, removed])
    l11, l01 = caption_nll(model, both, plus * 2, captions * 2).chunk(2)
    l10, l00 = caption_nll(model, both, minus * 2, captions * 2).chunk(2)
    u = l10 - l11
    return x, torch.stack([u, u - (l00 - l01)], dim=1)


class Selector:
    """One learned selection pass per image, sharing IFCap's unmasked soft prompt."""
    def __init__(self, checkpoint, retrieval, encoder, device):
        self.predictor = UtilityPredictor()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.predictor.load_state_dict(state.get("model", state))
        self.predictor.to(device).eval()
        # Same nouns as TRAIN, without deserializing 145k CLIP tensors each epoch.
        with TRAIN.with_name("flickr30k_with_entities.pickle").open("rb") as stream:
            nouns = {s.strip(): e for e, s in pickle.load(stream)}
        self.groups = {key: candidates([nouns[s.strip()] for s in captions])
                       for key, captions in retrieval.items()}
        names = sorted({item.name for group in self.groups.values() for item in group})
        self.index = {name: i for i, name in enumerate(names)}
        if names:
            self.vectors = encode_names(names, encoder, device)

    @torch.no_grad()
    def predict(self, key, query, soft, retrieved, attention):
        group = self.groups[key]
        if not group:
            return torch.empty(0, 2)
        ids = [self.index[e.name] for e in group]
        support = torch.tensor([e.support for e in group], device=query.device)
        x = features(query.expand(len(group), -1), soft.expand(len(group), -1, -1),
                     retrieved.expand(len(group), -1, -1), attention.expand(len(group), -1),
                     self.vectors[ids], support)
        return self.predictor(x).cpu()

    def decide(self, key, pred, threshold):
        group = self.groups[key]
        names = select(group, pred, threshold)
        diagnostics = {e.name: {"utility": u, "interaction": i, "support": sum(e.support)}
                       for e, (u, i) in zip(group, pred.tolist())}
        return names, diagnostics
