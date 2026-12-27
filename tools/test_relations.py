"""No model downloads. Directed features, weak supervision and the matched control."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ClipCap import MappingNetwork
from relation_facts import sentence
from relation_index import build
from relation_audit import measure
from relation_mapper import RelationBank, RelationMapper, rank_loss, ridge_features
from consensus import unit
from token_filter import TokenMapper


def doc(color):
    return [('A','a','DET','det',2,0),(color,color,'ADJ','amod',2,2),
            ('shirt','shirt','NOUN','ROOT',2,8)]


class RelationTests(unittest.TestCase):
    def test_order_and_multiplicity(self):
        action = [('men','man','NOUN','nsubj',1,0),('photograph','photograph','VERB','ROOT',1,4),
                  ('women','woman','NOUN','dobj',1,15)]
        self.assertEqual(sentence(action),{('photograph','agent','man'),('photograph','object','woman')})
        idx = build([doc('white')]*2+[doc('red')]*3+[action]*5)
        self.assertEqual(idx['groups'].tolist(),[[0,1,2],[0,2,3],[1,3,5],[1,4,5]])
        self.assertEqual(idx['links'][0].tolist(),[0,0,0])
        self.assertFalse(np.array_equal(idx['links'][3],idx['links'][4]))
        counts = idx['groups']
        bank = SimpleNamespace(links=idx['links'],group_keys=torch.tensor(counts[:,0]*5+counts[:,1]),
                               support=torch.tensor(counts[:,2]))
        votes = RelationBank.votes(bank,torch.tensor([1,7]),torch.tensor([[1,2,0],[1,2,3]]))
        self.assertEqual(votes.tolist(),[[2,3,0],[0,0,5]])

    def test_loss_abstains_and_ranks_only_confirmed_over_unattested(self):
        ids = torch.tensor([[1,2,3,0]])
        scores = torch.tensor([[0.,1.,3.,12.]],requires_grad=True)
        links = torch.tensor([[[3,1,2],[3,1,4],[3,1,7],[0,0,0]]])
        votes = torch.tensor([[2,0,1,0]])
        loss,n,pairs = rank_loss(scores,ids,links,votes,torch.ones_like(scores))
        loss.backward()
        self.assertEqual((int(n),int(pairs)),(1,1))
        self.assertLess(scores.grad[0,0],0)
        self.assertGreater(scores.grad[0,1],0)
        self.assertEqual(scores.grad[0,2:].tolist(),[0.,0.])
        empty = rank_loss(scores,ids,links,torch.zeros_like(votes),torch.ones_like(scores))
        self.assertEqual(float(empty[0]),0.)

    def test_off_retains_word_filter_and_empty_bank_is_safe(self):
        torch.manual_seed(42)
        seq = torch.tensor([[1,2,0],[3,2,0]]*4)
        edges = torch.tensor([[1,0],[2,0]]*4)
        normal = unit(torch.randn(8,12))
        lex,rel = ridge_features(normal,seq,edges,4,3)
        bank = SimpleNamespace(normal=normal,features=normal,center=normal.mean(0),seq=seq,
            direction=lex,idf=torch.tensor([0.,3.,4.,5.]),roles=['','amod'],edges=edges,
            lex=lex,rel=rel,links=torch.tensor([[0,0,0],[2,1,1],[2,1,3]]),
            sha='12'*32,index_digest='13'*32,nouns=[['shirt']]*8,words=lambda _:['white','shirt'])
        mapper=RelationMapper(MappingNetwork(2,12,3,16,num_layers=1,num_heads=2,k=5),bank)
        mapper.eval()
        q,near=normal[:1],torch.arange(7)[None]
        tokens,original=TokenMapper.prepare(mapper,bank,q,near)
        memory,hard=mapper.prepare(bank,q,near)
        enabled=mapper(q,memory)
        enabled.square().sum().backward()
        for layer in (mapper.out,mapper.project_text,mapper.preference[-1],mapper.window):
            self.assertGreater(float(layer.weight.grad.norm()),0.)
        mapper.no_relations=True
        expected=mapper.base(q,tokens.base)
        torch.testing.assert_close(mapper(q,memory),expected)
        self.assertEqual(hard,original)
        self.assertFalse(mapper.disabled)
        self.assertFalse(torch.equal(enabled,expected))
        mapper.no_relations=False
        bank.edges.zero_()
        empty,_=mapper.prepare(bank,q,near)
        torch.testing.assert_close(mapper(q,empty),expected)

    def test_missing_word_and_reattachment_are_separate(self):
        refs=[doc('white')]*3+[doc('black')[:2]+[('guitar','guitar','NOUN','ROOT',2,8)]]*2
        memory = [refs[0],refs[-1]]
        stats,shared,missing,rivals = measure(refs,memory,doc('black'))
        self.assertEqual((len(shared),len(missing),len(rivals)),(2,2,2))
        self.assertEqual(stats['suspect'],1)
        self.assertEqual(stats['full'],0)
        self.assertEqual(measure(refs,memory,[])[0]['suspect'],0)
        self.assertEqual(measure(refs,memory,[])[0]['missing_word'],1)
