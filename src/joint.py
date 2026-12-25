"""Joint IFCap/CPUL: preserve the prompt structure, learn continuous noun weights."""
from pathlib import Path
import pickle

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from cpul import K, UtilityPredictor, candidates, features

TEMPERATURE = 0.10
MAX_MIX = 0.30
NEIGHBORS = 7


def attach(model, vectors):
    # Frozen CLIP dictionary travels with the student for standalone inference.
    model.utility = UtilityPredictor()
    model.register_buffer("noun_vectors", vectors)


def canonical(text):
    return " ".join(text.casefold().split())


def unique_rows(rows):
    # Canonical duplicates must never be retrievable as the training target.
    result = {}
    for row in rows:
        result.setdefault(canonical(row[1]), row)
    return list(result.values())


@torch.no_grad()
def retrieve(query, bank, ids):
    """Top seven on the exact noisy query used for this training step."""
    if len(bank) <= NEIGHBORS:
        raise ValueError("Not enough distinct training captions")
    with torch.autocast(query.device.type, enabled=False):
        scores = query.to(bank.dtype) @ bank.T
        scores.scatter_(1, ids[:, None], -torch.inf)
        return scores.topk(NEIGHBORS, dim=1).indices


class Vocabulary:
    def __init__(self, tokenizer, nouns):
        self.names = sorted({n for group in nouns for n in group})
        self.index = {n: i for i, n in enumerate(self.names)}
        self.pieces = dict(zip(self.names, tokenizer(
            [" " + name for name in self.names], add_special_tokens=False)["input_ids"]))
        self.head = tokenizer.encode("There are")
        self.tail = tokenizer.encode(" in image.")
        self.comma = tokenizer.encode(",")
        self.empty = tokenizer.encode(" something")

    def prompt(self, group, anchors):
        # Segment IDs let all subwords of an anchor share the same gate.
        positions = {item.name: i for i, item in enumerate(group)}
        tokens = list(self.head)
        owners = [-1] * len(tokens)
        for i, name in enumerate(anchors or [None]):
            if i:
                tokens.extend(self.comma)
                owners.extend([-1] * len(self.comma))
            pieces = self.empty if name is None else self.pieces[name]
            tokens.extend(pieces)
            owners.extend([len(group) if name is None else positions[name]] * len(pieces))
        return tokens + self.tail, owners + [-1] * len(self.tail)


def eval_vocabulary(tokenizer, retrieval):
    with Path("annotations/flickr30k/flickr30k_with_entities.pickle").open("rb") as stream:
        lookup = {s.strip(): nouns for nouns, s in pickle.load(stream)}
    vocab = Vocabulary(tokenizer, lookup.values())
    groups = {key: candidates([lookup[s.strip()] for s in caps])
              for key, caps in retrieval.items()}
    return vocab, groups


def mixed_inputs(model, vocab, query, retrieved, groups, anchors, captions=None):
    """One path for training and inference. Only target tokens depend on captions."""
    device = query.device
    soft, att = model.mapping_network(query, retrieved, return_attention=True)
    batch = len(groups)
    if captions is None:
        captions = [[] for _ in groups]
    # Last valid slot per image is a neutral 'something' alternative. It also
    # handles images with no candidates, without a softmax over an empty set.
    width = max(map(len, groups)) + 1
    flat, positions, support, noun_ids = [], [], [], []
    tokens, owners, targets = [], [], []
    bag_ids, offsets = [], []
    for b, (group, keep, y) in enumerate(zip(groups, anchors, captions)):
        prefix, owner = vocab.prompt(group, keep)
        tokens.append(torch.tensor(prefix + y))
        targets.append(torch.tensor([-100] * len(prefix) + y))
        owners.append(torch.tensor(owner + [-1] * len(y)))
        for i, item in enumerate(group):
            flat.append(b)
            positions.append(i)
            support.append(item.support)
            noun_ids.append(vocab.index[item.name])
            offsets.append(len(bag_ids))
            bag_ids.extend(vocab.pieces[item.name])

    ids = pad_sequence(tokens, batch_first=True).to(device)
    labels = pad_sequence(targets, batch_first=True, padding_value=-100).to(device)
    owner = pad_sequence(owners, batch_first=True, padding_value=-1).to(device)
    embeddings = model.word_embed(ids)
    rows = torch.arange(batch, device=device)
    neutral = torch.tensor(list(map(len, groups)), device=device)
    logits = query.new_full((batch, width), -torch.inf)
    logits[rows, neutral] = 0.
    utilities = query.new_zeros((batch, width))
    if flat:
        r = torch.tensor(flat, device=device)
        col = torch.tensor(positions, device=device)
        mask = torch.tensor(support, dtype=torch.bool, device=device)
        x = features(query[r], soft[r].float(), retrieved[r], att[r].float(),
                     model.noun_vectors[noun_ids], mask)
        u = model.utility(x)[:, 0].float()
        utilities[r, col] = u
        logits[r, col] = u / TEMPERATURE + mask.sum(1).float().log()
    weights = logits.softmax(dim=1)
    neutral_embedding = model.word_embed(torch.tensor(vocab.empty, device=device)).mean(0)
    alternative = weights[rows, neutral, None] * neutral_embedding
    if flat:
        noun_emb = F.embedding_bag(torch.tensor(bag_ids, device=device),
                                   model.gpt.transformer.wte.weight,
                                   torch.tensor(offsets, device=device), mode="mean")
        alternative = alternative.index_add(0, r, weights[r, col, None] * noun_emb.float())

    # The original prompt keeps at least 70% weight. Punctuation, template
    # and teacher-forced caption tokens are never changed by the gate.
    gates = MAX_MIX * torch.sigmoid(-utilities / TEMPERATURE)
    blend = gates.gather(1, owner.clamp_min(0)).masked_fill(owner < 0, 0)
    hard = torch.lerp(embeddings.float(), alternative[:, None].float(), blend[..., None])
    return torch.cat([soft.float(), hard], dim=1), labels, weights, gates


def caption_loss(model, embeddings, labels):
    # GPT-2 is causal and all padding is on the right. Project only the states
    # that predict real caption tokens, avoiding a [B, prompt+caption, V] tensor.
    hidden = model.gpt.transformer(inputs_embeds=embeddings, use_cache=False).last_hidden_state
    valid = labels.ne(-100)
    logits = model.gpt.lm_head(hidden[:, -labels.shape[1]-1:-1][valid])
    return F.cross_entropy(logits.float(), labels[valid])
