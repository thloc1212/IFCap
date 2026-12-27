"""Localize high-confidence contradictions by repairing ONE word in a natural retrieval."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
import os
from pathlib import Path

import numpy as np
import torch

from evidence_mining import (check_groups, digest, documents, download, MODEL, NLI, REV,
                             TRAIN_GROUPS)
from fidf import PRE

SUPPORT, CONFLICT, UNKNOWN, IGNORE = 0, 1, 2, -100
MIN_IDF = 3.
MAX_REPAIRED = .20
MIN_ORIGINAL = .85


def proposals(rows, docs, weights, counts):
    for q,a,b in rows:
        left, right = docs[a], docs[b]
        home, away = counts[q//5], counts[b//5]
        for op,i,j,k,l in SequenceMatcher(None,left,right,autojunk=False).get_opcodes():
            if op != 'replace' or j-i != 1 or l-k != 1:
                continue
            x,y = left[i],right[k]
            if (min(weights[x],weights[y]) >= MIN_IDF and x in docs[q] and not away[x]
                    and not home[y] and away[y]>=2 and right.count(y)==1):
                yield int(q),int(a),int(b),i,k


def repair(texts, row):
    _,a,b,i,k = row
    def words(t):
        return [(w,span) for w,span in PRE.pre_tokenize_str(t.casefold()) if w.isalnum()]
    original = texts[b].casefold()
    lo,hi = words(original)[k][1]
    return original[:lo] + words(texts[a])[i][0] + original[hi:]


def prepare(texts, triples):
    docs,weights = documents(texts)
    counts = [Counter(t for d in docs[i:i+5] for t in set(d)) for i in range(0,len(docs),5)]
    rows = list(proposals(triples['conflict'],docs,weights,counts))
    edited = [repair(texts,r) for r in rows]
    print("Single-token repairs:",len(rows),flush=True)
    return docs,weights,counts,rows,edited


def accepted(rows, scores, docs):
    # Both directions of the token task use exactly the same retrieval and position.
    # Exclude ambiguous localizations and duplicated witnesses.
    valid = [j for j,(old,new) in enumerate(scores) if old>=MIN_ORIGINAL and new<=MAX_REPAIRED]
    freq = Counter((rows[j][0],rows[j][2]) for j in valid)
    for j in valid:
        q,a,b,i,k = rows[j]
        if freq[q,b] != 1:
            continue
        y = docs[b][k]
        peers = [u for u in range(b//5*5,b//5*5+5)
                 if y in docs[u] and docs[u] != docs[b]]
        if peers:
            yield j, (q,peers[0],b,k)


def support_index(docs, counts, seq, size):
    # Each key encodes an image group and one stem. Use int64 for all arithmetic.
    stems = {w:i+1 for i,w in enumerate(sorted(set().union(*(c.keys() for c in counts))))}
    lookup = np.zeros(size,dtype=np.int64)
    ids = np.fromiter((stems[w] for d in docs for w in d),dtype=np.int64)
    lookup[seq[seq!=0]] = ids
    if not np.array_equal(lookup[seq[seq!=0]],ids):
        raise ValueError('Training word IDs disagree with tokenization')
    keys = sorted(g*size+stems[w] for g,c in enumerate(counts) for w,n in c.items() if n>=2)
    return lookup,np.asarray(keys,dtype=np.int64)


def save(directory, data, triples, docs, counts, rows, scores):
    good = list(accepted(rows,scores,docs))
    if len(good)<128:
        raise ValueError('Too few unambiguous single-token repairs')
    matched = np.asarray([r for j,r in good],dtype=np.int64)
    lookup,keys = support_index(docs,counts,data['seq'].numpy(),len(data['idf']))
    neutral = triples['neutral'][:,[0,2]]
    stats = Counter(c[w]>=2 for i,d in enumerate(docs) for c in [counts[i//5]] for w in d)
    info = dict(bank=data['sha'],groups=digest(TRAIN_GROUPS),teacher=MODEL,revision=REV,
                triples=digest(directory/'triples.npz'),
                thresholds=dict(idf=MIN_IDF,before=MIN_ORIGINAL,after=MAX_REPAIRED),
                counts=dict(proposals=len(rows),matched=len(matched),neutral=len(neutral),
                            tokens=sum(stats.values()),repeated=stats[True],uncertain=stats[False]))
    target = directory/'token_labels.npz'
    with target.with_suffix('.part').open('wb') as stream:
        np.savez_compressed(stream,lookup=lookup,keys=keys,matched=matched,neutral=neutral,
                            repairs=np.asarray([rows[j] for j,_ in good],dtype=np.int64),
                            scores=scores[[j for j,_ in good]])
    os.replace(target.with_suffix('.part'),target)
    info['sha256'] = digest(target)
    (directory/'token_labels.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print("Token supervision:",info['counts'],flush=True)


def main():
    from consensus import load_index
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir',type=Path,required=True)
    parser.add_argument('--device',required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    cache = Path(os.environ['IFCAP_HOME'])/'cache'
    data = load_index(cache,readout=False)
    texts = data['texts']
    check_groups(texts,json.loads(TRAIN_GROUPS.read_bytes()))
    meta = json.loads((args.out_dir/'triples.json').read_bytes())
    path = args.out_dir/'triples.npz'
    if (meta['bank']!=data['sha'] or meta['groups']!=digest(TRAIN_GROUPS) or
            meta['revision']!=REV or meta['teacher']!=MODEL or meta['sha256']!=digest(path)):
        raise ValueError('Unexpected source of candidate pairs')
    with np.load(path,allow_pickle=False) as raw:
        triples = dict(raw)
    docs,_,counts,rows,edited = prepare(texts,triples)
    nli = NLI([t.casefold() for t in texts]+edited,download(cache/('nli-'+REV)),args.device)
    pairs = [(q,r) for j,(q,a,b,i,k) in enumerate(rows) for r in (b,len(texts)+j)]
    scores = nli(pairs)[:,0].reshape(-1,2)
    save(args.out_dir,data,triples,docs,counts,rows,scores)


if __name__=='__main__':
    main()
