"""Paired validation diagnostics after decoding. No training, no rescoring captions."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

from relation_facts import sentence, alternatives
from relation_index import parse


def words(doc):
    return {w for _,w,p,*_ in doc if p in ('ADJ','NOUN','PROPN','VERB','NUM')}


def endpoints(edge):
    return {edge[0],edge[2]}


def measure(refs, memory, prediction):
    gt = Counter(link for s in refs for link in sentence(s))
    common = {link for link in gt if gt[link]>=2}
    retrieved = set().union(*(sentence(s) for s in memory))
    generated = sentence(prediction)
    gw = set().union(*(words(s) for s in refs))
    rw = set().union(*(words(s) for s in memory))
    pw = words(prediction)
    full = any(len(sentence(s))>=2 and sentence(s)<=retrieved and words(s)<=rw for s in refs)
    strong = common & retrieved
    missing = strong-generated
    rivals = [(x,y) for x in sorted(missing) for y in sorted(generated-set(gt))
              if endpoints(y)<=gw&rw and alternatives(x,y)]
    lost = [x for x in missing if not endpoints(x)<=pw]
    stats = dict(images=1,full=int(full),shared=int(bool(strong)),any_missing=int(bool(missing)),
                 missing_word=int(bool(lost)),both_words=int(len(missing)>len(lost)),
                 suspect=int(bool(rivals)),full_suspect=int(full and bool(rivals)),
                 links=len(strong),retained=len(strong & generated),missing=len(missing),lost_word=len(lost))
    return stats,sorted(strong),sorted(missing),rivals


def compare(enabled,disabled,train,out,parser=parse):
    if len(enabled)!=len(disabled) or not enabled:
        raise ValueError('Unpaired validation outputs')
    raw = []
    for a,b in zip(enabled,disabled):
        for k in ('image_name','captions','train_rows'):
            if a[k]!=b[k]:
                raise ValueError('Control must keep retrieval and references fixed')
        if (a['split']!='val' or b['split']!='val' or len(a['captions'])!=5
                or len(a['train_rows'])!=7):
            raise ValueError('Flickr30k validation only')
        raw.extend([a['prediction'],b['prediction'],*a['captions'],*[train[k] for k in a['train_rows']]])
    unique = list(dict.fromkeys(raw))
    docs = dict(zip(unique,parser(unique),strict=True))
    totals = {'on':Counter(),'off':Counter()}
    keys = ['image','on','off','shared','missing_on','missing_off','suspect_on','suspect_off',
            'full','covered_reference',*[f'GT{i+1}' for i in range(5)],*[f'R{i+1}' for i in range(7)]]
    def show(seq):
        return ' | '.join(' '.join(e) for e in seq)
    with (out/'relation-audit.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        for a,b in zip(enabled,disabled):
            refs = [docs[s] for s in a['captions']]
            texts = [train[k] for k in a['train_rows']]
            mem = [docs[s] for s in texts]
            missed,suspects = [],[]
            for name,row in (('on',a),('off',b)):
                stats,shared,missing,pairs = measure(refs,mem,docs[row['prediction']])
                totals[name].update(stats)
                missed.append(show(missing))
                suspects.append(' | '.join(' '.join(x)+' -> '+' '.join(y) for x,y in pairs))
            retrieved = set().union(*(sentence(s) for s in mem))
            rw = set().union(*(words(s) for s in mem))
            full = [i+1 for i,s in enumerate(refs) if len(sentence(s))>=2
                    and sentence(s)<=retrieved and words(s)<=rw]
            writer.writerow([a['image_name'],a['prediction'],b['prediction'],show(shared),*missed,*suspects,
                             int(bool(full)),','.join(map(str,full)),*a['captions'],*texts])
    (out/'relation-audit.json').write_text(json.dumps(totals,indent=2)+'\n',encoding='utf8')
    print("Validation relation diagnostics",totals,flush=True)
    return totals


def main():
    from consensus import load_index
    parser = argparse.ArgumentParser()
    for name in ('on','off','out_dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    texts = load_index(Path(os.environ['IFCAP_HOME'])/'cache',readout=False)['texts']
    args.out_dir.mkdir(parents=True,exist_ok=True)
    compare(json.loads(args.on.read_bytes()),json.loads(args.off.read_bytes()),texts,args.out_dir)


if __name__=='__main__':
    main()
