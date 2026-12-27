"""CLIP-grounded, directed relation attention on top of the word filter."""
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from consensus import unit
from evidence_mining import digest, TRAIN_GROUPS
from relation_index import FORMAT, PARSER, PARSER_VERSION
from token_filter import TokenBank, TokenMapper

WEIGHT = .05


def ridge_features(normal, words, edges, nwords, nedges):
    """Solve once in CLIP space. Sum transformed caption vectors per lemma and edge."""
    t = normal.cpu().float()
    t = t - t.mean(0)
    gram = t.T @ t
    ridge = gram.trace()/t.size(1)
    x = torch.linalg.solve(gram + ridge*torch.eye(t.size(1)), t.T).T.contiguous()
    def aggregate(table,n):
        row,col = table.nonzero(as_tuple=True)
        mat = torch.sparse_coo_tensor(torch.stack((table[row,col].long(),row)),
                                      torch.ones(len(row)),(n,len(t)))
        y = torch.sparse.mm(mat,x)
        return y.div_(y.norm(dim=1,keepdim=True).clamp_min(1e-9))
    return aggregate(words,nwords),aggregate(edges,nedges)


class RelationBank(TokenBank):
    def __init__(self,data,device,directory,*,training):
        super().__init__(data,device)
        directory = Path(directory)
        meta = json.loads((directory/'relations.json').read_bytes())
        index = directory/'relations.npz'
        if (meta['format']!=FORMAT or meta['parser']!=PARSER or meta['parser_version']!=PARSER_VERSION
                or meta['bank']!=self.sha or meta['sha256']!=digest(index)):
            raise ValueError("Wrong train relation index")
        self.index_digest = meta['sha256']
        with np.load(index,allow_pickle=False) as table:
            self.vocab = table['vocab'].tolist()
            self.roles = table['roles'].tolist()
            links = torch.from_numpy(table['links']).long()
            words = torch.from_numpy(table['words'])
            edges = torch.from_numpy(table['edges'])
            if len(words)!=len(self.texts) or len(edges)!=len(words) or len(links)!=1+meta['labels']:
                raise ValueError("Truncated train relation index")
            if training:
                if meta['groups']!=digest(TRAIN_GROUPS):
                    raise ValueError("Training caption groups changed")
                g,k,n = torch.from_numpy(table['groups']).long().T
                self.group_keys = (g*len(links)+k).to(device)
                self.support = n.to(device)
        lex,rel = ridge_features(self.normal,words,edges,len(self.vocab),len(links))
        self.lex = lex.to(device)
        self.rel = rel.to(device)
        self.links = links.to(device)
        self.edges = edges.to(device)

    def votes(self,idx,ids):
        keys = idx[:,None]//5*len(self.links)+ids
        pos = torch.searchsorted(self.group_keys,keys).clamp_max(len(self.group_keys)-1)
        return self.support[pos].masked_fill(self.group_keys[pos]!=keys,0)


class RelationEvidence(NamedTuple):
    tokens: object
    ids: torch.Tensor
    links: torch.Tensor
    scores: torch.Tensor
    values: torch.Tensor
    multiplicity: torch.Tensor

    @property
    def near(self):
        return self.tokens.near


def rank_loss(scores,ids,links,votes,multiplicity):
    """Compare corroborated links with alternatives. Singletons abstain."""
    valid = ids.ne(0)
    pos = valid & votes.ge(2)
    other = valid & votes.eq(0)
    # Equal total mass for duplicate evidence, regardless of retrieval frequency.
    w = pos.float()/multiplicity
    adjusted = scores - multiplicity.log()
    # Padding and singleton references carry no negative supervision.
    logp = adjusted.masked_fill(~(pos|other),-1e4).log_softmax(1)
    active = pos.any(1) & other.any(1)
    retrieval = -(logp*w).sum(1)/w.sum(1).clamp_min(1)
    retrieval = (retrieval*active).sum()/active.sum().clamp_min(1)
    head,role,dep = links.unbind(2)
    def same(x):
        return x[:,:,None]==x[:,None,:]
    rivals = (pos[:,:,None] & other[:,None,:] & same(role) & (same(head)|same(dep)))
    paired = rivals.float()/(multiplicity[:,:,None]*multiplicity[:,None,:])
    contrast = F.softplus(scores[:,None,:]-scores[:,:,None])
    return .5*(retrieval+(paired*contrast).sum()/paired.sum().clamp_min(1)),active.sum(),rivals.any(2).any(1).sum()


class RelationMapper(TokenMapper):
    def __init__(self,base,bank):
        super().__init__(base,bank)
        self.register_buffer("relation_signature",torch.tensor(list(bytes.fromhex(bank.index_digest)),
                                                              dtype=torch.uint8))
        self.no_relations = False
        dim = bank.normal.size(1)
        model_dim = base.rt_linear.out_features
        self.roles = nn.Embedding(len(bank.roles),16,padding_idx=0)
        self.project_text = nn.Linear(dim,48,bias=False)
        self.encode_links = nn.Sequential(nn.Linear(4*48+16,128),nn.LayerNorm(128),nn.GELU())
        self.preference = nn.Sequential(nn.Linear(128+5,48),nn.GELU(),nn.Linear(48,1))
        self.query = nn.Linear(model_dim,128,bias=False)
        self.key = nn.Linear(128,128,bias=False)
        self.out = nn.Linear(128,model_dim,bias=False)
        self.gain = nn.Parameter(torch.tensor(.05))

    def prepare(self,bank,q,near,original=None):
        tokens,prompts = super().prepare(bank,q,near,original)
        b,k = near.shape
        ids = bank.edges[near].long().flatten(1)
        valid = ids.ne(0)
        links = bank.links[ids]
        head,role,dep = links.unbind(2)
        left,right,edge = bank.lex[head],bank.lex[dep],bank.rel[ids]
        # Raw query at inference. No batch centering or image distribution fitting.
        q = unit(q)
        scale = q.shape[-1]**.5
        def match(x):
            return (x*q[:,None]).sum(-1)*scale
        a,c,e = match(left),match(right),match(edge)
        text = bank.normal[near]
        mult = (ids[:,:,None]==ids[:,None,:]).sum(2).float()
        copies = ids.size(1)//k
        context = self.project_text(text).repeat_interleave(copies,dim=1)
        features = torch.cat([self.project_text(left), self.project_text(right),
                              self.project_text(edge),context],dim=2)
        values = self.encode_links(torch.cat((features*scale,self.roles(role)),dim=-1))
        stats = torch.stack((a,c,e,match(text).repeat_interleave(copies,dim=1),mult.log()),dim=2)
        correction = self.preference(torch.cat((values,stats),dim=-1)).squeeze(-1)
        score = ((a+c+e)*.5 + correction).masked_fill(~valid,-1e4)
        return RelationEvidence(tokens,ids,links,score,values,mult),prompts

    def forward(self,q,memory):
        base = self.base(q,memory.tokens.base)
        if self.no_relations:
            return base
        logits = self.query(base) @ self.key(memory.values).transpose(1,2)/128**.5
        logits = logits.float()+(memory.scores-memory.multiplicity.log())[:,None,:]
        # Always allow an empty selection. A row without evidence yields exactly zero.
        attention = F.pad(logits,(0,1)).softmax(-1)[:,:,:-1]
        update = self.out(attention.to(memory.values.dtype) @ memory.values)
        scale = base.detach().float().square().mean(-1,keepdim=True).sqrt()
        update = F.layer_norm(update.float(),(base.size(-1),))
        confidence = attention.sum(-1,keepdim=True)
        return base+(self.gain.tanh()*scale*confidence*update).to(base.dtype)

    def supervision(self,bank,idx,memory):
        votes = bank.votes(idx,memory.ids)
        return rank_loss(memory.scores,memory.ids,memory.links,votes,memory.multiplicity)


def describe(bank,memory,i,limit=5):
    chosen = []
    seen = set()
    for j in memory.scores[i].argsort(descending=True).tolist():
        key = int(memory.ids[i,j])
        if not key or key in seen:
            continue
        seen.add(key)
        h,r,d = memory.links[i,j].tolist()
        chosen.append([bank.vocab[h],bank.roles[r],bank.vocab[d],round(float(memory.scores[i,j]),4)])
        if len(chosen)==limit:
            break
    return chosen
