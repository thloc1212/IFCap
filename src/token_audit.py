"""Optional CPU audit of weak word supervision. Uses only the train split."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from consensus import load_index, unit
from evidence_mining import digest, documents
from fidf import tokenize
from token_mining import MIN_IDF, repair


def holdout(t,docs,weights):
    """Retrieval sees one noisy caption. Predict repetition in a held-out fifth caption."""
    groups = np.random.default_rng(307).choice(len(t)//5,size=2000,replace=False)
    torch.manual_seed(307)
    q = unit(t[groups*5]+torch.randn(len(groups),t.size(1))*.016**.5)
    result = Counter()
    for start in range(0,len(groups),100):
        rows = (q[start:start+100]@t.T).topk(24).indices.tolist()
        for g,row in zip(groups[start:start+100],rows):
            refs = docs[g*5:g*5+5]
            banned = set(refs)
            counts = Counter(w for d in refs[:4] for w in set(d))
            held = set(refs[4])
            idx = [j for j in row if j//5!=g and docs[j] not in banned and docs[j]][:7]
            if len(idx)!=7:
                raise ValueError('Insufficient neighbors')
            for j in idx:
                labels = set()
                for w in docs[j]:
                    if weights[w]<MIN_IDF:
                        continue
                    label = 'supported' if counts[w]>=2 else 'single' if counts[w] else 'absent'
                    labels.add(label)
                    result[label] += 1
                    result[label+'5'] += int(w in held)
                result['mixed'] += int({'supported','absent'}<=labels)
                result['retrieved'] += 1
    return dict(result)


def probe(t,data,matched):
    """Can a text prototype rank the paired queries for this fixed word? No optimization."""
    center = t.mean(0)
    sets = data['sets'].long()
    row,col = sets.nonzero(as_tuple=True)
    sparse = torch.sparse_coo_tensor(torch.stack((sets[row,col],row)),torch.ones(len(row)),
                                     (len(data['idf']),len(t)))
    proto = torch.sparse.mm(sparse,t-center)
    q,p,b,k = torch.from_numpy(matched).T
    term = data['seq'][b,k].long()
    d = proto[term]
    for g in (q//5,b//5):
        idx = g[:,None]*5+torch.arange(5)
        d -= ((t[idx]-center)*(sets[idx]==term[:,None,None]).any(-1,keepdim=True)).sum(1)
    keep = d.norm(dim=1)>.01
    d = unit(d[keep])
    torch.manual_seed(304)
    def rank(noise):
        def similarity(idx):
            x = t[idx[keep]]
            if noise:
                x = unit(x+torch.randn_like(x)*.016**.5)
            return (unit(x-center)*d).sum(1)
        return float((similarity(p)>similarity(q)).float().mean())
    return dict(prototype_cases=int(keep.sum()),clean=rank(False),noisy=rank(True))


def export(path,texts,docs,weights,table):
    groups = [Counter(w for d in docs[i:i+5] for w in set(d)) for i in range(0,len(docs),5)]
    terms = set()
    mixed = 0
    with path.open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['query_id','retrieval_id','peer_id','query','retrieval','token_position_zero_based',
                         'conflict','replacement','support_idf_ge3','unknown_idf_ge3','repaired',
                         'p_before','p_after','supporting_query_for_same_word'])
        for (_,p,_,_),r,scores in zip(table['matched'],table['repairs'],table['scores'],strict=True):
            q,a,b,i,k = r
            tokens = tokenize(texts[b])
            tags = [' '.join(z for pos,(z,x) in enumerate(zip(tokens,docs[b]))
                              if pos!=k and (groups[q//5][x]>=2)==hit and weights[x]>=MIN_IDF)
                    for hit in [True,False]]
            mixed += int(bool(tags[0]))
            terms.add(docs[b][k])
            writer.writerow([q,b,p,texts[q],texts[b],k,tokens[k],tokenize(texts[a])[i],tags[0],
                             tags[1],repair(texts,r),*np.round(scores,4),texts[p]])
    queries = table['matched'][:,0]
    return dict(mixed=mixed,unique_stems=len(terms),unique_queries=len(set(queries)),unique_images=len(set(queries//5)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir',type=Path,required=True)
    parser.add_argument('--out_dir',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(3,torch.get_num_threads()))
    data = load_index(Path(os.environ['IFCAP_HOME'])/'cache',readout=False)
    path = args.run_dir/'token_labels.npz'
    meta = json.loads((args.run_dir/'token_labels.json').read_bytes())
    if data['sha']!=meta['bank'] or digest(path)!=meta['sha256']:
        raise ValueError('Unexpected caption bank or token supervision')
    with np.load(path,allow_pickle=False) as raw:
        table = dict(raw)
    t = unit(data['features'])
    docs,weights = documents(data['texts'])
    args.out_dir.mkdir(parents=True,exist_ok=True)
    result = dict(meta['counts'],**export(args.out_dir/'token-pairs.csv',data['texts'],docs,weights,table),
                  **probe(t,data,table['matched']),holdout=holdout(t,docs,weights))
    print(result)
    (args.out_dir/'pilot.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
