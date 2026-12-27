"""Flickr30k train text only. Build weak same-scene/contradiction/unknown triples."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from fidf import STEM, tokenize

MODEL = 'cross-encoder/nli-MiniLM2-L6-H768'
REV = 'b95119ce93d3e065de6214e38cd4a97b0f2f2c6d'
THRESHOLDS = dict(min_fidf=.60, conflict=.85, neutral=.65, max_positive_conflict=.1)
TRAIN_GROUPS = Path("annotations/flickr30k/train_captions.json")
HASHES = {
    'model.safetensors': 'ec9c5b6a08b60d7a01b465c7ed44b496244dfd1bed3274c95875a74cea89ab35',
    'config.json': '8b0e41caff7567c0f53e6983f35591c3dec59507c9173ab125c5823394fb57f3',
    'tokenizer.json': '82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6',
    'tokenizer_config.json': 'e06f5c3c435fc0255b08b5574cd574eec685390f60c85b27f83d785eb8ecaaa1',
    'special_tokens_map.json': '378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d',
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_groups(texts, groups):
    if len(texts) != 5*len(groups) or any(len(group) != 5 for group in groups.values()):
        raise ValueError("Expected five captions per training image")
    if any(a.strip(' .') != b.strip(' .') for a,b in zip(texts, (s for g in groups.values() for s in g))):
        raise ValueError("Train caption order does not match CLIP bank")


def documents(texts):
    stem = lru_cache(maxsize=None)(STEM.stem)
    docs = [tuple(stem(w) for w in tokenize(s)) for s in texts]
    df = Counter(w for d in docs for w in set(d))
    return docs, {w: 1+math.log((len(docs)+1)/(1+c)) for w,c in df.items()}


def candidates(docs, weights):
    """Closest stemmed F_IDF rival with independently recurring, opposing details."""
    sets = list(map(set, docs))
    pop = [Counter(w for s in sets[i:i+5] for w in s) for i in range(0,len(sets),5)]
    mass = [sum(weights[w] for w in sorted(s)) for s in sets]
    anchors = [sorted(s, key=lambda w:(-weights[w],w))[:5] for s in sets]
    posts = defaultdict(list)
    for i, row in enumerate(anchors):
        for pair in combinations(row, 2):
            if len(posts[pair]) <= 96:
                posts[pair].append(i)
    seen = set()
    for i, a in enumerate(sets):
        others = set()
        for pair in combinations(anchors[i],2):
            if len(posts[pair]) <= 96:
                others.update(posts[pair])
        top, best = 0., None
        g = pop[i//5]
        for j in sorted(others):
            if i//5 == j//5:
                continue
            b = sets[j]
            common = a & b
            if len(common) < 2:
                continue
            f = 2*sum(weights[w] for w in sorted(common))/(mass[i]+mass[j])
            if f <= top or round(f,4) < THRESHOLDS["min_fidf"]:
                continue
            h = pop[j//5]
            x = [w for w in a-b if g[w]>=2 and not h[w] and weights[w]>=3]
            y = [w for w in b-a if h[w]>=2 and not g[w] and weights[w]>=3]
            if x and y:
                order = lambda w: (weights[w],w)
                top, best = f, (i,j,round(f,4),max(x,key=order),max(y,key=order))
        if best:
            key = tuple(sorted(best[:2]))
            if key not in seen:
                seen.add(key)
                yield best


def witnesses(rows, docs, weights):
    def score(i,j):
        a,b = set(docs[i]),set(docs[j])
        return 2*sum(weights[w] for w in sorted(a&b))/sum(weights[w] for w in sorted(a)+sorted(b))
    for i,j,f,x,y in rows:
        for a,b,t in ((i,j,x),(j,i,y)):
            ids = [q for q in range(a//5*5,a//5*5+5) if t in docs[q] and docs[q] not in (docs[a],docs[b])]
            if ids:
                yield max(ids,key=lambda k:score(k,a)),a,b,f


def download(directory):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    directory.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
                                                               status_forcelist=[429,500,502,503,504])))
        for name, sha in HASHES.items():
            path = directory/name
            if path.is_file() and digest(path) == sha:
                continue
            print("Downloading frozen text teacher",name,flush=True)
            tmp = directory/f"{name}.{os.getpid()}.part"
            with session.get(f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}",
                             stream=True,timeout=120) as result, tmp.open('wb') as stream:
                result.raise_for_status()
                for block in result.iter_content(1<<20):
                    stream.write(block)
            if digest(tmp) != sha:
                raise ValueError("NLI model checksum mismatch: "+name)
            os.replace(tmp,path)
    return directory


class NLI:
    def __init__(self, texts, directory, device):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.tokenizer = AutoTokenizer.from_pretrained(directory,local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            directory,local_files_only=True,use_safetensors=True).to(device).eval()
        if self.model.config.id2label != {0:'contradiction',1:'entailment',2:'neutral'}:
            raise ValueError("Unexpected teacher labels")
        self.device, self.texts = device, texts

    @torch.inference_mode()
    def __call__(self,pairs):
        vals = []
        batch = 256 if str(self.device).startswith('cuda') else 32
        for s in range(0,len(pairs),batch):
            rows = pairs[s:s+batch]
            if s % (batch*40) == 0:
                print("NLI pairs",s,"/",len(pairs),flush=True)
            inputs = self.tokenizer([self.texts[i] for i,j in rows],[self.texts[j] for i,j in rows],
                                    truncation=True,max_length=128,padding=True,return_tensors="pt")
            vals.append(self.model(**inputs.to(self.device)).logits.float().softmax(-1).cpu().numpy())
        return np.concatenate(vals) if vals else np.zeros((0,3))


def label(rows, docs, weights, nli):
    probs = nli([(a,b) for i,j,*_ in rows for a,b in ((i,j),(j,i))]).reshape(-1,2,3)
    result = {}
    for name,col in [('conflict',0),('neutral',2)]:
        threshold = THRESHOLDS[name]
        matches = [r for r,v in zip(rows,probs) if min(v[:,col])>=threshold]
        triples = list(witnesses(matches,docs,weights))
        scores = nli([(q,t) for q,a,b,f in triples for t in (a,b)]).reshape(-1,2,3)
        good = [(q,a,b) for (q,a,b,_),(pos,neg) in zip(triples,scores)
                if pos[0]<THRESHOLDS['max_positive_conflict'] and neg[col]>=threshold]
        result[name] = np.asarray(good,dtype=np.int64).reshape(-1,3)
        print(name,len(matches),"candidate pairs,",len(good),"verified triples",flush=True)
    return result


def main():
    from consensus import load_index
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir',type=Path,required=True)
    parser.add_argument('--device',required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(),4))
    cache = Path(os.environ['IFCAP_HOME'])/'cache'
    data = load_index(cache,readout=False)
    texts,sha = data['texts'],data['sha']
    del data
    check_groups(texts,json.loads(TRAIN_GROUPS.read_bytes()))
    print('Mining training captions by F_IDF and independent scene support...',flush=True)
    docs,weights = documents(texts)
    rows = list(candidates(docs,weights))
    print('Train-only candidate pairs:',len(rows),flush=True)
    teacher = NLI(texts,download(cache/('nli-'+REV)),args.device)
    arrays = label(rows,docs,weights,teacher)
    if any(len(v)<128 for v in arrays.values()):
        raise ValueError('Too few independent examples for the discriminator')
    args.out_dir.mkdir(parents=True,exist_ok=True)
    target = args.out_dir/'triples.npz'
    with target.with_suffix('.part').open('wb') as stream:
        np.savez_compressed(stream,**arrays)
    os.replace(target.with_suffix('.part'),target)
    info = dict(sha256=digest(target),bank=sha,groups=digest(TRAIN_GROUPS),teacher=MODEL,revision=REV,
                thresholds=THRESHOLDS,candidates=len(rows),counts={k:len(v) for k,v in arrays.items()})
    (args.out_dir/'triples.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
