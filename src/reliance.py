"""Selective retrieval reliance. All interventions operate on training text only."""
import random
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from utils import compose_discrete_prompts

# Distinct alternatives in the same broad category, not free-form random noise.
GROUPS = (
    "dog cat horse cow sheep goat bird duck rabbit elephant bear",
    "bicycle motorcycle car truck bus train boat airplane helicopter tractor",
    "shirt jacket coat dress skirt sweater uniform suit",
    "hat helmet cap crown",
    "guitar piano violin drum trumpet flute",
    "baseball football basketball soccer tennis hockey volleyball",
    "beach forest park field mountain desert lake river pool street",
    "chair bench couch bed table",
    "camera phone microphone book newspaper umbrella bag",
)
TERMS = {w: tuple(g.split()) for g in GROUPS for w in g.split()}
ALIASES = {"bicycle": ("bike", "bikes", "cycling", "cyclist"), "motorcycle": ("motorbike", "bike", "motorcyclist"),
           "airplane": ("plane", "planes"), "couch": ("sofa",), "car": ("automobile",),
           "street": ("road",), "person": ("people",), "cow": ("cattle",)}


def words(text):
    return set(re.findall("[a-z]+", text.lower()))


def mentioned(noun, tokens):
    return any(x in tokens for x in (noun, noun + "s", noun + "es", *ALIASES.get(noun, ())))


@dataclass(frozen=True)
class Pair:
    row: int
    noun: str
    foil: str
    pos: int
    branch: str


def options(text, nouns, ids, token_ids):
    """Only score an exact whole noun represented by one leading-space GPT token."""
    tokens = words(text)
    pairs = []
    for noun in sorted(set(nouns).intersection(token_ids)):
        token = token_ids[noun]
        if noun not in tokens or token not in ids:
            continue
        choices = [n for n in TERMS[noun] if n != noun and n not in nouns and not mentioned(n, tokens)]
        if choices:
            pairs.append((noun, ids.index(token), choices))
    return pairs


def choose_pairs(choices, neighbors, limit):
    result = []
    for j, possible in enumerate(choices):
        if not possible:
            continue
        noun, pos, negatives = random.choice(possible)
        # Prefer plausible distractors already seen in retrieval.
        local = [n for n in negatives if n in neighbors[j]]
        foil = random.choice(local or negatives)
        result.append(Pair(j, noun, foil, pos, "hard" if len(result) % 2 == 0 else "soft"))
        if len(result) == limit:
            break
    return result


@torch.no_grad()
def text_bank(encoder, device):
    import clip
    names = [*sorted(TERMS), "something"]
    prompts = ["A photo of " + ("something" if n == "something" else
               ("an " if n[0] in "aeiou" else "a ") + n) + "." for n in names]
    feats = encoder.encode_text(clip.tokenize(prompts).to(device)).float()
    return dict(zip(names, feats))


def contexts(query, retrieved, anchors, pairs, bank):
    """Block order +, neutral, -. Query, branch and all other evidence stay fixed."""
    rows = [p.row for p in pairs]
    q = query[rows].repeat(3, 1)
    rt = retrieved[rows].repeat(3, 1, 1)
    prompts = []
    slots, replacements = [], []
    for case in ("noun", "neutral", "foil"):
        for p in pairs:
            name = getattr(p, case, "something")
            fixed = [x for x in anchors[p.row] if x not in (p.noun, p.foil)]
            if p.branch == "hard":
                prompts.append(fixed + [name])
            elif p.branch == "soft":
                slots.append(len(prompts))
                replacements.append(bank[name])
                prompts.append(fixed)
            else:
                raise ValueError("Unknown intervention branch")
    if slots:
        rt[slots, -1] = torch.stack(replacements)
    return q, rt, prompts


def encode(model, tokenizer, q, rt, prompts, prefixes):
    soft = model.mapping_network(q, rt)
    hard = [compose_discrete_prompts(tokenizer, p).tolist() for p in prompts]
    seq = [torch.tensor(h + y) for h, y in zip(hard, prefixes)]
    lengths = torch.tensor([len(s) for s in seq], device=q.device) + soft.shape[1]
    ids = pad_sequence(seq, batch_first=True).to(q.device)
    inputs = torch.cat((soft.float(), model.word_embed(ids)), dim=1)
    return inputs, lengths


def hidden(model, inputs):
    return model.gpt.transformer(inputs_embeds=inputs, use_cache=False).last_hidden_state


def clean_loss(model, tokenizer, q, rt, prompts, captions):
    inputs, lengths = encode(model, tokenizer, q, rt, prompts, captions)
    states = hidden(model, inputs)
    # The last len(caption) positions before the final token predict it causally.
    sizes = torch.tensor([len(y) for y in captions], device=q.device)
    pos = torch.arange(states.shape[1], device=q.device)[None, :]
    valid = (pos >= (lengths - sizes - 1)[:, None]) & (pos < (lengths - 1)[:, None])
    labels = torch.tensor([t for y in captions for t in y], device=q.device)
    return F.cross_entropy(model.gpt.lm_head(states[valid]).float(), labels)


def targeted_scores(model, tokenizer, q, rt, prompts, captions, pairs):
    prefixes = [captions[p.row][:p.pos] for p in pairs]
    labels = torch.tensor([captions[p.row][p.pos] for p in pairs] * 3, device=q.device)
    inputs, lengths = encode(model, tokenizer, q, rt, prompts, prefixes * 3)
    idx = torch.arange(len(labels), device=q.device)
    logits = model.gpt.lm_head(hidden(model, inputs)[idx, lengths-1]).float()
    return F.log_softmax(logits, dim=-1)[idx, labels].chunk(3)


def reliance_loss(plus, neutral, minus, margin=.2, tolerance=.1):
    # Stop-gradient prevents satisfying the margin by worsening the reference.
    baseline = neutral.detach()
    use = F.relu(margin + baseline - plus).mean()
    resist = F.relu(baseline - minus - tolerance).mean()
    return use, resist
