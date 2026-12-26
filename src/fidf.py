"""Mine contextual directions from Flickr30k's released train-only text features."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import pickle
import time

import numpy as np
from nltk.stem.snowball import EnglishStemmer
from tokenizers.pre_tokenizers import BertPreTokenizer


TRAIN = Path("annotations/flickr30k/flickr30k_texts_features_ViT-B32.pickle")
SETTINGS = dict(anchors=5, max_posting=128, neighbors=8, min_full=.48,
                min_context=.65, min_support=5, min_agreement=.20)
PRE = BertPreTokenizer()
STEM = EnglishStemmer()


def tokenize(text):
    return tuple(w for w, _ in PRE.pre_tokenize_str(text.casefold()) if w.isalnum())


def idf(docs):
    counts = Counter(w for doc in docs for w in set(doc))
    return {w: 1 + math.log((len(docs)+1)/(df+1)) for w, df in counts.items()}


def fidf(a, b, weights):
    """Binary TF. Removing all changed tokens on either side can leave empty contexts."""
    a, b = set(a), set(b)
    denom = math.fsum(map(weights.__getitem__, a)) + math.fsum(map(weights.__getitem__, b))
    return 2 * math.fsum(map(weights.__getitem__, a & b)) / denom if denom else 0.


def neighbors(docs, weights, cfg):
    """Bounded inverted index, then exact weighted unigram F1 within candidates."""
    sets = [set(doc) for doc in docs]
    mass = [math.fsum(map(weights.__getitem__, s)) for s in sets]
    keys = [sorted(s, key=lambda w: (-weights[w], w))[:cfg["anchors"]] for s in sets]
    posts = defaultdict(list)
    for i, row in enumerate(keys):
        for pair in combinations(row, 2):
            if len(posts[pair]) <= cfg["max_posting"]:
                posts[pair].append(i)
    for i, row in enumerate(keys):
        candidates = set()
        for pair in combinations(row, 2):
            posting = posts[pair]
            if len(posting) <= cfg["max_posting"]:
                candidates.update(posting)
        best = []
        for j in candidates:
            if j == i:
                continue
            overlap = math.fsum(map(weights.__getitem__, sets[i] & sets[j]))
            score = 2 * overlap / (mass[i]+mass[j])
            if score >= cfg["min_full"]:
                best.append((-score, j))
        yield i, sorted(best)[:cfg["neighbors"]]


def align(a, b, weights, threshold):
    """Extract a single unambiguous replacement from a token alignment."""
    edits = [op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
             if op[0] == "replace"]
    if len(edits) != 1:
        return
    _, s, t, u, v = edits[0]
    left, right = a[s:t], b[u:v]
    if set(left).intersection(b) or set(right).intersection(a):
        return
    x, y = a[:s] + a[t:], b[:u] + b[v:]
    score = fidf(x, y, weights)
    if score >= threshold:
        return left, right, score, tuple(sorted(set(x).intersection(y)))


def mine_pairs(docs, weights, cfg):
    groups = defaultdict(list)
    seen = set()
    for i, hits in neighbors(docs, weights, cfg):
        for neg, j in hits:
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            edit = align(docs[i], docs[j], weights, cfg["min_context"])
            if edit:
                a, b, context, words = edit
                left, right = (i, j) if a < b else (j, i)
                groups[tuple(sorted((a, b)))].append((context, -neg, left, right, words))
        if (i+1) % 25000 == 0:
            print(f"F_IDF: ranked {i+1}/{len(docs)} captions", flush=True)
    return groups


def independent(rows):
    """A sentence and a shared context contribute at most once per direction."""
    used, contexts, keep = set(), set(), []
    for score, full, i, j, context in sorted(rows, reverse=True):
        if i in used or j in used or context in contexts:
            continue
        keep.append((i, j, score))
        used.update((i, j))
        contexts.add(context)
    return keep


def unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def aggregate(diff, w):
    """Weighted mean unit difference and mean cosine across *different* examples."""
    w = np.asarray(w, dtype=np.float64)
    w /= w.sum()
    d = unit(diff)
    total = (w[:, None]*d).sum(axis=0)
    diagonal = w @ w
    agreement = (total @ total - diagonal) / (1 - diagonal)
    return unit(total), float(agreement)


def estimate(groups, features, cfg):
    for key, rows in sorted(groups.items()):
        if len(rows) < cfg["min_support"]:
            continue
        if tuple(map(STEM.stem, key[0])) == tuple(map(STEM.stem, key[1])):
            continue
        samples = independent(rows)
        if len(samples) < cfg["min_support"]:
            continue
        i, j, w = zip(*samples)
        diff = features[list(i)] - features[list(j)]
        if (np.linalg.norm(diff, axis=1) < 1e-6).any():
            continue
        axis, agreement = aggregate(diff, w)
        if agreement < cfg["min_agreement"]:
            continue
        yield key, samples, axis, agreement


def text_digest(texts):
    h = hashlib.sha256()
    for s in texts:
        h.update(s.encode("utf8") + b"\0")
    return h.hexdigest()


def build(records, cfg=SETTINGS):
    captions = [r[1] for r in records]
    docs = [tokenize(s) for s in captions]
    weights = idf(docs)
    ids = defaultdict(list)
    for idx, doc in enumerate(docs):
        if doc:
            ids[doc].append(idx)
    unique = list(ids)
    indices = list(ids.values())
    groups = mine_pairs(unique, weights, cfg)
    print(f"F_IDF: {len(groups)} candidate replacements before stability check", flush=True)
    features = unit(np.stack([records[ii[0]][2].numpy() for ii in indices]).astype(np.float32))
    if not np.isfinite(features).all():
        raise ValueError("Non-finite train features")
    pairs, axes, links = [], [], []
    for (a, b), samples, direction, consistency in estimate(groups, features, cfg):
        k = len(axes)
        axes.append(direction)
        pairs.append(dict(left=" ".join(a), right=" ".join(b), contexts=len(samples),
                          agreement=round(consistency, 5),
                          mean_fidf=round(float(np.mean([s[2] for s in samples])), 5),
                          examples=[[indices[i][0], indices[j][0]] for i, j, _ in samples[:3]]))
        for i, j, score in samples:
            for doc_id, sign in ((i, 1), (j, -1)):
                for ix in indices[doc_id]:
                    links.append((ix, k, sign, score))
    if not axes:
        raise ValueError("No stable contextual directions. Check the training corpus.")
    rows, columns, signs, strength = zip(*links)
    summary = dict(settings=cfg, captions=len(captions), unique=len(unique),
                   text_sha256=text_digest(captions), vocabulary=len(weights),
                   candidates=len(groups), directions=len(axes), covered=len(set(rows)),
                   contexts=sum(p["contexts"] for p in pairs), pairs=pairs)
    bank = dict(axes=np.asarray(axes, np.float32), rows=np.array(rows, np.int32),
                columns=np.array(columns, np.int32), signs=np.array(signs, np.int8),
                strength=np.array(strength, np.float32))
    return summary, bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, required=True)
    out = parser.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with TRAIN.open("rb") as f:
        records = pickle.load(f)
    if len(records) != 145000:
        raise ValueError("Unexpected Flickr30k train size")
    report, bank = build(records)
    path = out / "fidf.npz"
    with (out / "fidf.npz.tmp").open("wb") as f:
        np.savez_compressed(f, **bank)
    os.replace(out / "fidf.npz.tmp", path)
    report["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    tmp = out / "fidf.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, out / "fidf.json")
    print({k: v for k, v in report.items() if k != "pairs"}, flush=True)
    print(f"Mining completed in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
