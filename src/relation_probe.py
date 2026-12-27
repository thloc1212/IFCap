"""Optional frozen CLIP diagnostic on existing validation retrieval, outside training."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import json
import os
import pickle

import numpy as np
import torch

from consensus import load_index, unit
from evidence_mining import digest
from relation_facts import alternatives, phrases, sentence
from relation_index import parse
from relation_mapper import ridge_features


def cases(rows,texts):
    if not rows or any(row['split']!='val' for row in rows):
        raise ValueError("Validation only")
    lines = list(dict.fromkeys(s for row in rows for s in
                               row['captions']+[texts[i] for i in row['train_rows']]))
    docs = dict(zip(lines,parse(lines),strict=True))
    for row in rows:
        refs = Counter(x for s in row['captions'] for x in sentence(docs[s]))
        options = {}
        for i in row['train_rows']:
            s = texts[i]
            for key,span in phrases(docs[s],s).items():
                options.setdefault(key,(span,i))
        for x,(a,j) in options.items():
            if refs[x]<2:
                continue
            for y,(b,k) in options.items():
                if y in refs or not alternatives(x,y) or j==k or x[1]!=y[1] or a==b:
                    continue
                changed = 0 if x[0]!=y[0] else 2
                yield row['image_name'],j,k,a,b,x[changed],y[changed],x,y


@torch.inference_mode()
def run(args):
    import clip
    rows = json.loads(args.predictions.read_bytes())
    data = load_index(Path(os.environ['IFCAP_HOME'])/'cache',readout=False)
    path = args.index/'relations.npz'
    meta = json.loads((args.index/'relations.json').read_bytes())
    if meta['bank']!=data['sha'] or meta['sha256']!=digest(path):
        raise ValueError("Wrong relation index")
    samples = list(cases(rows,data['texts']))
    texts = sorted({s for row in samples for s in row[3:7]})
    model,_ = clip.load(str(args.clip),device=args.device,jit=False)
    encoded = {}
    for start in range(0,len(texts),64):
        batch = texts[start:start+64]
        z = unit(model.encode_text(clip.tokenize(batch,truncate=True).to(args.device))).cpu()
        encoded.update(zip(batch,z))
    del model
    with open('annotations/flickr30k/val_captions_ViT-B32.pickle','rb') as f:
        q = {k:unit(v) for k,v,_ in pickle.load(f)}
    t = unit(data['features'])
    with np.load(path,allow_pickle=False) as table:
        lex,rel = ridge_features(t,torch.from_numpy(table['words']),torch.from_numpy(table['edges']),
                                 len(table['vocab']),len(table['links']))
        vocab,roles = table['vocab'].tolist(),table['roles'].tolist()
        ids = {w:i for i,w in enumerate(vocab)}
        index = {(vocab[h],roles[r],vocab[d]):i for i,(h,r,d) in enumerate(table['links'])}
    results = []
    with args.out.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['image','positive','other','word+','word-','sentence','word','span',
                    'ridge_tokens','ridge_relation','ridge_combined'])
        for image,j,k,a,b,l,r,x,y in samples:
            word = lex[ids[l]]-lex[ids[r]]
            link = rel[index[x]]-rel[index[y]]
            vals = [float(q[image]@v) for v in (t[j]-t[k],encoded[l]-encoded[r],encoded[a]-encoded[b],
                                                word,link,word+link)]
            w.writerow([image,a,b,l,r,*vals])
            results.append(vals)
    print("Pairs",len(results),"positive margin rates",(np.asarray(results)>0).mean(0))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('predictions','index','clip','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--device',default='cpu')
    run(p.parse_args())
