"""Build a compact index of sentence-level syntactic edges from the train split."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from relation_facts import sentence

PARSER = 'en_core_web_sm'
PARSER_VERSION = '3.8.0'
FORMAT = 1


def parse(texts):
    import spacy
    nlp = spacy.load(PARSER, disable=['ner'])
    if nlp.meta['version'] != PARSER_VERSION:
        raise ValueError("Wrong dependency parser")
    for i,doc in enumerate(nlp.pipe(texts,batch_size=256),1):
        if i%10000==0:
            print("Train text parsing",i,"/",len(texts),flush=True)
        yield [(t.text,t.lemma_.lower(),t.pos_,t.dep_,t.head.i,t.idx) for t in doc]


def build(docs):
    vocab = {'':0}
    roles = {'':0}
    links = {(0,0,0):0}
    words,edges = [],[]
    group_keys, votes = [],Counter()
    for i,doc in enumerate(docs):
        fs = sorted(sentence(doc))
        lemmas = {w for _,w,p,*_ in doc if p in ('ADJ','NOUN','PROPN','VERB','NUM')}
        lemmas.update(w for h,_,d in fs for w in (h,d))
        words.append([vocab.setdefault(w,len(vocab)) for w in sorted(lemmas)])
        keys = []
        for h,r,d in fs:
            key = (vocab[h],roles.setdefault(r,len(roles)),vocab[d])
            keys.append(links.setdefault(key,len(links)))
        edges.append(keys)
        votes.update(keys)
        if i%5==4:
            group_keys.extend((i//5,k,v) for k,v in sorted(votes.items()))
            votes.clear()
    if len(words)%5 or len(links)<2:
        raise ValueError("Expected train caption groups with syntactic evidence")
    def pack(rows):
        table = np.zeros((len(rows),max(map(len,rows))),dtype=np.int32)
        for j,row in enumerate(rows):
            table[j,:len(row)] = row
        return table
    return dict(edges=pack(edges),words=pack(words),links=np.asarray(list(links),dtype=np.int32),
                groups=np.asarray(group_keys,dtype=np.int32),roles=np.asarray(list(roles)),
                vocab=np.asarray(list(vocab)))


def save(directory,bank_sha,docs):
    from evidence_mining import digest, TRAIN_GROUPS
    arrays = build(docs)
    if len(arrays['edges'])!=145000:
        raise ValueError("Incomplete Flickr30k train bank")
    path = directory/'relations.npz'
    with path.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,**arrays)
    os.replace(path.with_suffix('.part'),path)
    meta = dict(format=FORMAT,parser=PARSER,parser_version=PARSER_VERSION,
                bank=bank_sha,groups=digest(TRAIN_GROUPS),sha256=digest(path),
                labels=len(arrays['links'])-1,occurrences=int(np.count_nonzero(arrays['edges'])),
                supported=int((arrays['groups'][:,2]>=2).sum()))
    (directory/'relations.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print("Train-only relation index",meta,flush=True)


def main():
    from consensus import load_index
    from evidence_mining import check_groups, TRAIN_GROUPS
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir',type=Path,required=True)
    args = parser.parse_args()
    data = load_index(Path(os.environ['IFCAP_HOME'])/'cache',readout=False)
    check_groups(data['texts'],json.loads(TRAIN_GROUPS.read_bytes()))
    texts,sha = data['texts'],data['sha']
    del data
    save(args.out_dir,sha,parse(texts))


if __name__=='__main__':
    main()
