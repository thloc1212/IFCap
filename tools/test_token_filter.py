"""Standalone checks for localized labels, token interventions, and IFCap integration."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import pickle
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ClipCap import MappingNetwork
from consensus import build_index
import consensus_run
from token_filter import TokenBank, TokenMapper, Targets, hard_votes, trace
from token_mining import accepted, prepare, support_index, IGNORE, SUPPORT, UNKNOWN


class TokenTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        texts = ['red suitcase outside', 'a red suitcase.', 'a worker', 'luggage', 'station']
        texts += ['a blue suitcase.', 'blue luggage', 'hotel', 'nobody', 'city']
        texts += [f'caption {i} with repeated words repeated' for i in range(90)]
        records = [(['suitcase'],t,torch.randn(12)) for t in texts]
        data = build_index(records,readout=False)
        self.bank = TokenBank(dict(data,sha='ab'*32),'cpu')
        self.mapper = TokenMapper(MappingNetwork(2,12,3,16,num_layers=1,num_heads=2,k=5),self.bank)
        docs,_,counts,rows,repairs = prepare(texts,{'conflict':[(0,1,5)]})
        self.docs,self.rows,self.repairs = docs,rows,repairs
        lookup,keys = support_index(docs,counts,data['seq'].numpy(),len(data['idf']))
        self.targets = Targets(torch.from_numpy(lookup),torch.from_numpy(keys),
                               torch.tensor([[0,6,5,1]]),torch.tensor([[0,10]]))

    def test_one_edit_and_safe_abstention(self):
        self.assertEqual(self.repairs,['a red suitcase.'])
        self.assertEqual(list(accepted(self.rows,[(.95,.10)],self.docs)),[(0,(0,6,5,1))])
        for scores in [(.80,.10),(.96,.80)]:
            self.assertFalse(list(accepted(self.rows,[scores],self.docs)))
        self.assertFalse(list(accepted(self.rows*2,[(.99,.10)]*2,self.docs)))
        row = self.bank.seq[[5,5]].long()
        labels = self.targets.labels(torch.tensor([0,6]),row)
        self.assertEqual(labels[0,1],UNKNOWN)
        self.assertEqual(labels[1,1],SUPPORT)
        self.assertEqual(labels[0,2],SUPPORT)
        self.assertTrue((labels[:,3:]==IGNORE).all())

    def test_query_conditioned_logits_and_two_gradient_paths(self):
        idx = torch.tensor([0,6])
        q = self.bank.normal[idx]
        near = self.bank.neighbors(q,idx)
        self.assertFalse((near//5==idx[:,None]//5).any())
        mem,_ = self.mapper.prepare(self.bank,q,near)
        self.assertEqual(mem.probs.shape,(2,7,self.bank.seq.size(1),3))
        self.assertTrue((mem.probs[mem.ids==0]==0).all())
        same = self.bank.seq[[10,10]].long()[:,None]
        logits = self.mapper.classify(self.bank,q,same)
        self.assertFalse(torch.allclose(logits[0],logits[1]))
        self.assertFalse(torch.allclose(logits[:,0,3],logits[:,0,5]))
        self.mapper(q,mem).square().mean().backward(retain_graph=True)
        self.assertGreater(self.mapper.scorer[-1].weight.grad.norm(),0)
        self.mapper.zero_grad()
        self.mapper.auxiliary(self.bank,self.targets,idx,mem,samples=3).backward()
        self.assertGreater(self.mapper.window.weight.grad.norm(),0)
        self.assertGreater(self.mapper.project.weight.grad.norm(),0)

    def test_per_word_filter_and_identity(self):
        ids = [5]*3 + [10]*4
        self.bank.nouns[5] = ['suitcase','blue']
        flags = [[False,True,False]]*3 + [[False]*6]*4
        self.assertEqual(hard_votes(self.bank,ids,flags),['suitcase'])
        self.assertEqual(hard_votes(self.bank,ids,flags,['unmapped','blue']),['unmapped'])
        near = torch.tensor([ids])
        q = self.bank.normal[[0]]
        scores = torch.zeros((1,7,6,3))
        scores[:,:3,1,1] = 12
        scores[:,:3,2,0] = 12
        with patch.object(self.mapper,'classify',return_value=scores):
            mem,words = self.mapper.prepare(self.bank,q,near)
            self.assertEqual(words,[['suitcase']])
            self.assertFalse(torch.allclose(mem.base,self.bank.features[near[:,:5]]))
            row = trace(self.bank,mem,0,True)
            audit = trace(self.bank,mem,0,False,validation_refs=['a suitcase'])
            self.assertEqual(audit['validation_mentions'][1],[0,3])
            self.assertGreaterEqual(audit['validation_mentions'][0][0],3)
            self.assertEqual(row['mixed_retrievals'],3)
            self.assertEqual(row['token_probabilities'][0][1][0],'blue')
            self.mapper.disabled = True
            raw,words = self.mapper.prepare(self.bank,q,near,[['blue','suitcase']])
            self.assertEqual(words,[['blue','suitcase']])
            self.assertTrue(torch.equal(raw.base,self.bank.features[near[:,:5]]))
            self.assertFalse(raw.signed.any())

    def test_test_trace_uses_released_rows_without_reference_access(self):
        model = torch.nn.Module()
        model.mapping_network = self.mapper
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        weights = out/'weights.pt'
        torch.save(model.state_dict(),weights)
        (out/'test_captions_ViT-B32.pickle').write_bytes(
            pickle.dumps([('a.jpg',torch.randn(12),['withheld']*5)]))
        def encode(m,t,q,memory,prompts,prefixes):
            self.assertEqual(prefixes,[[]])
            return m.mapping_network(q,memory),[3]
        self.enterContext(patch.object(consensus_run,'encode',side_effect=encode))
        self.enterContext(patch.object(consensus_run,'greedy',return_value=['a suitcase']))
        self.enterContext(patch.object(consensus_run,'Path',side_effect=lambda s:
                                       out if s=='annotations/flickr30k' else Path(s)))
        released = {'a.jpg':([5,6,7,8,9,10,11],['suitcase'])}
        stub = self.enterContext(patch.object(consensus_run,'released_inputs',return_value=released))
        args = SimpleNamespace(checkpoint=weights,split='test',out_dir=out,bs=1,debug=False,
                               disc=True,token_disc=True,repair=False,no_evidence=False,
                               device='cpu',released_base=True)
        consensus_run.evaluate(args,self.bank,model,None)
        row, = json.loads((out/'flickr30k_generated_captions.json').read_bytes())
        self.assertEqual(row['train_rows'],released['a.jpg'][0])
        self.assertEqual(len(row['token_probabilities']),7)
        self.assertEqual(sum(row['token_counts']),sum(map(len,row['token_probabilities'])))
        self.assertNotIn('disc_probs',row)
        self.assertNotIn('validation_mentions',row)
        stub.assert_called_once_with(self.bank,['a.jpg'],count=7)
