"""Per-occurrence evidence classification for IFCap. All online inputs are inference-safe."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from consensus import unit
from discriminator import FilterBank
from evidence_mining import digest, TRAIN_GROUPS, REV
from fidf import STEM, tokenize
from token_mining import SUPPORT, CONFLICT, UNKNOWN, IGNORE, MIN_IDF
from utils import noise_injection

VETO = .60
GAIN = .25
SAMPLES = 64


class TokenEvidence(NamedTuple):
    near: torch.Tensor
    base: torch.Tensor
    ids: torch.Tensor
    logits: torch.Tensor
    probs: torch.Tensor
    signed: torch.Tensor


class Targets(NamedTuple):
    lookup: torch.Tensor
    keys: torch.Tensor
    matched: torch.Tensor
    neutral: torch.Tensor

    def labels(self, query_ids, tokens):
        """Sparse group index. A missing word is uncertain, never a negative by default."""
        key = (query_ids//5).reshape(-1,*([1]*(tokens.ndim-1))) * len(self.lookup) + self.lookup[tokens]
        ix = torch.searchsorted(self.keys,key).clamp_max(len(self.keys)-1)
        return torch.where(self.keys[ix]==key,SUPPORT,UNKNOWN).masked_fill(tokens==0,IGNORE)


def load_targets(directory,bank):
    directory = Path(directory)
    meta = json.loads((directory/'token_labels.json').read_bytes())
    path = directory/'token_labels.npz'
    if (meta['sha256']!=digest(path) or meta['bank']!=bank.sha or meta['revision']!=REV
            or meta['groups']!=digest(TRAIN_GROUPS) or meta['triples']!=digest(directory/'triples.npz')):
        raise ValueError('Token supervision does not match the train bank')
    with np.load(path,allow_pickle=False) as data:
        targets = Targets(*(torch.from_numpy(data[k]).to(bank.normal.device) for k in Targets._fields))
    lookup,keys,matched,neutral = targets
    if (lookup.shape!=bank.idf.shape or not len(keys) or not (keys[1:]>keys[:-1]).all()
            or matched.shape!=(meta['counts']['matched'],4) or neutral.shape!=(meta['counts']['neutral'],2)
            or not len(matched) or not len(neutral) or any(a.dtype!=torch.long for a in targets)):
        raise ValueError('Invalid token table')
    q,peer,b,k = matched.T
    n = len(bank.texts)
    if (matched.min()<0 or matched[:,:3].max()>=n or k.max()>=bank.seq.size(1)
            or neutral.min()<0 or neutral.max()>=n or (neutral[:,0]//5==neutral[:,1]//5).any()):
        raise ValueError('Invalid pair or location')
    tok = bank.seq[b,k].long()
    if not ((q//5!=b//5) & (peer//5==b//5) & (peer!=b) & (tok!=0)
            & (targets.labels(peer,tok)==SUPPORT) & (targets.labels(q,tok)==UNKNOWN)).all():
        raise ValueError('Ambiguous change of query')
    return targets


def directions(data):
    """Mean-centered CLIP text direction per word. One contribution per caption."""
    emb = unit(data['features'].cpu())
    sets = data['sets'].long().cpu()
    row,col = sets.nonzero(as_tuple=True)
    ids = sets[row,col]
    mat = torch.sparse_coo_tensor(torch.stack([ids,row]),torch.ones(len(row)),
                                  (len(data['idf']),len(emb)))
    return unit(torch.sparse.mm(mat,emb-emb.mean(0)))


@lru_cache(maxsize=65536)
def stem(word):
    return STEM.stem(word.casefold())


class TokenBank(FilterBank):
    def __init__(self,data,device):
        super().__init__(data,device)
        self.direction = directions(data).to(device)
        self.center = self.normal.mean(0)
        # Fewer words than occurrences. Recover spellings only on first use of each row.
        self.words = lru_cache(maxsize=145000)(lambda i: tokenize(self.texts[i]))


def hard_votes(bank,ids,blocked,original=None):
    """Veto only noun occurrences with aligned, conflicting tokens. Keep unmatched mentions."""
    counts, lost = Counter(),Counter()
    for i,flags in zip(ids,blocked):
        nouns = set(bank.nouns[i])
        counts.update(nouns)
        if not any(flags):
            continue
        words = [stem(w) for w in bank.words(i)]
        kept = {w for w,flag in zip(words,flags) if not flag}
        rejected = set(words)-kept
        lost.update(n for n in nouns if stem(n) in rejected)
    base = original if original is not None else [
        w for n,w in sorted(((n,w) for w,n in counts.items()),reverse=True) if n>=3]
    return [w for w in base if not lost[w] or counts[w]-lost[w]>=3]


def balanced(loss, masks, weights):
    terms = []
    for mask in masks:
        w = weights*mask
        terms.append((loss*w).sum()/w.sum().clamp_min(1.))
    return torch.stack(terms).mean()


class TokenMapper(nn.Module):
    def __init__(self,base,bank):
        super().__init__()
        self.base = base
        self.disabled = False
        self.register_buffer('signature',torch.tensor(list(bytes.fromhex(bank.sha)),dtype=torch.uint8))
        dim = bank.normal.size(1)
        self.project = nn.Linear(dim,64,bias=False)
        self.window = nn.Conv1d(66,64,kernel_size=5,padding=2)
        self.scorer = nn.Sequential(nn.Linear(130,64),nn.GELU(),nn.Linear(64,3))

    def classify(self,bank,q,ids):
        # Each occurrence sees query/word alignment and a +/-2 token window.
        b,k,t = ids.shape
        centered = unit(q-bank.center)
        proto = bank.direction
        cosine = (centered @ proto.T).gather(1,ids.flatten(1)).view_as(ids)
        words = F.embedding(ids,self.project(proto))
        match = self.project(centered)[:,None,None]*words*proto.size(1)
        x = torch.cat((match, (cosine*proto.size(1)**.5)[...,None], bank.idf[ids][...,None]/5),-1)
        x = x.masked_fill(ids[...,None]==0,0)
        context = self.window(x.reshape(b*k,t,-1).transpose(1,2)).transpose(1,2)
        return self.scorer(torch.cat((x,F.gelu(context.reshape(b,k,t,-1))),-1))

    def prepare(self,bank,q,near,original=None):
        ids = bank.seq[near].long()
        logits = self.classify(bank,q,ids)
        probs = logits.softmax(-1).masked_fill(ids[...,None]==0,0.)
        signed = probs[...,SUPPORT]-probs[...,CONFLICT]
        rejected = probs[...,CONFLICT]>VETO
        base = bank.features[near[:,:5]].float()
        if self.disabled:
            signed = torch.zeros_like(signed)
            rejected = torch.zeros_like(rejected)
        else:
            # Perturb the original five vectors along individual word directions.
            # Preserve their magnitudes and leave uncertain words close to neutral.
            w = bank.idf[ids[:,:5]]
            coeff = signed[:,:5]*w / w.norm(dim=-1,keepdim=True).clamp_min(1.)
            delta = (coeff[...,None]*bank.direction[ids[:,:5]]).sum(2)
            delta = delta/delta.norm(dim=-1,keepdim=True).clamp_min(1.)
            base = base.norm(dim=-1,keepdim=True)*unit(unit(base)+GAIN*delta)
        prompts = [hard_votes(bank,rows,flags,None if original is None else original[i])
                   for i,(rows,flags) in enumerate(zip(near.tolist(),rejected.tolist()))]
        return TokenEvidence(near,base,ids,logits,probs,signed), prompts

    def forward(self,q,memory):
        return self.base(q,memory.base)

    def auxiliary(self,bank,targets,idx,memory,samples=SAMPLES):
        # Online partial labels do not force an absent word to be a contradiction.
        y = targets.labels(idx,memory.ids)
        logp = memory.logits.log_softmax(-1)
        partial = torch.where(y==SUPPORT,-logp[...,SUPPORT],-torch.logsumexp(logp[...,1:],-1))
        online = balanced(partial,[y==SUPPORT,y==UNKNOWN],bank.idf[memory.ids])

        def sample(table):
            return table[torch.randint(len(table),(samples,),device=table.device)].T
        q,peer,b,k = sample(targets.matched)
        u,v = sample(targets.neutral)
        queries = torch.cat((q,peer,u))
        noisy = noise_injection(bank.normal[queries],variance=.016,device=idx.device)
        ids = bank.seq[torch.cat((b,b,v))].long()
        logits = self.classify(bank,noisy,ids[:,None])[:,0]
        # Same B, same word position, different queries. Only this position flips.
        labels = targets.labels(queries,ids)
        labels[:samples].masked_fill_(labels[:samples]==UNKNOWN,IGNORE)
        labels[torch.arange(samples,device=idx.device),k] = CONFLICT
        loss = F.cross_entropy(logits.transpose(1,2),labels,reduction='none',ignore_index=IGNORE)
        # Give equal weight to the two sides of the matched intervention.
        peer_loss = loss[torch.arange(samples,device=idx.device)+samples,k].mean()
        pairs = balanced(loss,[labels==i for i in (SUPPORT,CONFLICT,UNKNOWN)],bank.idf[ids])
        return .50*online + .375*pairs + .125*peer_loss


def trace(bank,memory,i,detail,validation_refs=None):
    """Measure reference mentions only after generation. Never feed them to the mapper."""
    ids = memory.near[i].tolist()
    counts = Counter()
    mixed = 0
    details = []
    if validation_refs is not None:
        reference = {stem(w) for text in validation_refs for w in tokenize(text)}
        weights = bank.idf[memory.ids[i]].tolist()
        mentions = [[0,0] for _ in range(3)]
    for rank,(j,probs) in enumerate(zip(ids,memory.probs[i].tolist())):
        words = bank.words(j)
        labels = [max(range(3),key=p.__getitem__) for p in probs[:len(words)]]
        counts.update(labels)
        mixed += int(SUPPORT in labels and CONFLICT in labels)
        if validation_refs is not None:
            for word,c,idf in zip(words,labels,weights[rank]):
                if idf >= MIN_IDF:
                    mentions[c][0] += int(stem(word) in reference)
                    mentions[c][1] += 1
        if detail:
            details.append([[w,*[round(x,4) for x in p]] for w,p in zip(words,probs)])
    result = dict(train_rows=ids,token_counts=[counts[c] for c in (SUPPORT,CONFLICT,UNKNOWN)],
                  mixed_retrievals=mixed)
    if detail:
        result['token_probabilities'] = details
    if validation_refs is not None:
        result['validation_mentions'] = mentions
    return result
