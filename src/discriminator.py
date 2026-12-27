"""Weak scene supervision. The frozen NLI teacher is never used by the captioner."""
from collections import Counter
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from consensus import CaptionBank, unit
from evidence_mining import check_groups, digest, TRAIN_GROUPS
from utils import noise_injection

WEIGHT = .10
SAMPLES = 64


class Filtered(NamedTuple):
    near: torch.Tensor
    base: torch.Tensor
    bias: torch.Tensor
    probs: torch.Tensor


def load_triples(directory, bank):
    directory = Path(directory)
    path = directory/'triples.npz'
    meta = json.loads((directory/'triples.json').read_bytes())
    if (meta['bank'] != bank.sha or meta['sha256'] != digest(path)
            or meta['groups'] != digest(TRAIN_GROUPS)):
        raise ValueError('Triples do not match training data')
    check_groups(bank.texts,json.loads(TRAIN_GROUPS.read_bytes()))
    tables = []
    with np.load(path, allow_pickle=False) as arrays:
        for name in ('conflict','neutral'):
            array = arrays[name]
            if (array.shape != (meta['counts'][name],3) or array.dtype != np.int64 or not len(array)
                    or array.min()<0 or array.max()>=len(bank.texts)):
                raise ValueError('Invalid triple table')
            table = torch.from_numpy(array).to(bank.normal.device)
            q,pos,other = table.T
            if not ((q//5==pos//5) & (q//5!=other//5) & (bank.codes[q]!=bank.codes[pos])
                    & (bank.codes[q]!=bank.codes[other]) & (bank.codes[pos]!=bank.codes[other])).all():
                raise ValueError('Invalid sibling or rival')
            tables.append(table)
    return tables


class FilterBank(CaptionBank):
    @torch.no_grad()
    def neighbors(self,q,idx=None):
        scores = unit(q) @ self.normal.T
        scores.masked_fill_(self.empty[None], -torch.inf)
        if idx is not None:
            # No target or sibling captions in the generation path, including duplicates.
            siblings = (idx//5)[:,None]*5 + torch.arange(5,device=idx.device)
            for code in self.codes[siblings].T:
                scores.masked_fill_(self.codes[None]==code[:,None], -torch.inf)
        vals,ids = scores.topk(7,dim=1)
        if not torch.isfinite(vals).all():
            raise ValueError("Insufficient training neighbors")
        return ids


def hard_filter(nouns, ids, base, conflicts):
    """Veto a noun only if every caption mentioning it is confidently in conflict."""
    mentions = [set(nouns[i]) for i in ids]
    if base is None:
        counts = Counter(w for words in mentions for w in words)
        base = [w for n,w in sorted(((n,w) for w,n in counts.items()),reverse=True) if n>=3]
    rejected = set().union(*(s for s,flag in zip(mentions,conflicts) if flag))
    retained = set().union(*(s for s,flag in zip(mentions,conflicts) if not flag))
    return [w for w in base if w not in rejected-retained]


class EvidenceMapper(nn.Module):
    def __init__(self, base, bank):
        super().__init__()
        self.base = base
        dim = bank.normal.size(1)
        self.register_buffer('center',unit(bank.normal.mean(0)))
        self.register_buffer('signature',torch.tensor(list(bytes.fromhex(bank.sha)),dtype=torch.uint8))
        self.scorer = nn.Sequential(nn.Linear(2*dim+1,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,3))
        self.disabled = False

    def logits(self,q,features):
        # Shared interactions only. No input slot, source image ID, or retrieval rank.
        def residual(x):
            return unit(x - (x*self.center).sum(-1,keepdim=True)*self.center)
        a = residual(unit(q))[:,None,:]
        b = residual(unit(features))
        scale = a.shape[-1]**.5
        return self.scorer(torch.cat((a*b*scale**2, (a-b).abs()*scale,
                                      (a*b).sum(-1,keepdim=True)*scale),dim=-1))

    def prepare(self,bank,q,near,original=None):
        features = bank.features[near].float()
        p = self.logits(q,features).softmax(-1)
        # Uncertain evidence has a neutral log prior. Keep all feature vectors intact.
        bias = p[:,:5,0]-p[:,:5,1]
        reject = p[:,:,1]>.80
        if self.disabled:
            bias = torch.zeros_like(bias)
            reject = torch.zeros_like(reject)
        prompts = [hard_filter(bank.nouns,ids,None if original is None else original[i],flags)
                   for i,(ids,flags) in enumerate(zip(near.tolist(),reject.tolist()))]
        return Filtered(near,features[:,:5],bias,p),prompts

    def forward(self,q,memory):
        return self.base(q,memory.base,retrieval_mask=None if self.disabled else memory.bias)

    def auxiliary(self,bank,tables,samples=SAMPLES):
        def draw(table):
            return table[torch.randint(len(table),(samples,),device=table.device)]
        tri = torch.cat([draw(t) for t in tables])
        q = noise_injection(bank.normal[tri[:,0]],variance=.016,device=tri.device)
        logits = self.logits(q,bank.normal[tri[:,1:]])
        support = logits[:,0]
        conflict = logits[:samples,1]
        unknown = logits[samples:,1]
        # Same total weight per class despite two positive batches.
        ce = (-support.log_softmax(1)[:,0].mean() - conflict.log_softmax(1)[:,1].mean()
              -unknown.log_softmax(1)[:,2].mean())/3
        return ce
