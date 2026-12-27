"""Checks for scene isolation, weak evidence labels and the inference control."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
import json
import pickle
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ClipCap import MappingNetwork
from consensus import build_index
from discriminator import EvidenceMapper, FilterBank, hard_filter
from evidence_mining import candidates, check_groups, documents, label, witnesses
import consensus_run


class DiscriminatorTests(unittest.TestCase):
    def test_scene_membership_and_independent_witness(self):
        texts = ['a worker is carrying a red suitcase downtown', 'red case'] + ['empty']*3
        texts += ['a worker is carrying a blue suitcase downtown', 'blue case'] + ['empty']*3
        texts += ['unrelated '+str(i) for i in range(90)]
        groups = {i:texts[i:i+5] for i in range(0,len(texts),5)}
        check_groups(texts,groups)
        with self.assertRaises(ValueError):
            check_groups(texts[::-1],groups)
        docs,weights = documents(texts)
        pairs = list(candidates(docs,weights))
        self.assertEqual(len(pairs),1)
        self.assertEqual([r[:3] for r in witnesses(pairs,docs,weights)],[(1,0,5),(6,5,0)])
        def nli(rows):
            # A contradictory reverse pair alone does not qualify. The independent
            # witness must also disagree, otherwise there is no negative label.
            return np.array([[.94,.04,.02] if (a,b) in [(0,5),(5,0),(1,5)] else [.01,.8,.19]
                             for a,b in rows]).reshape(-1,3)
        result = label(pairs,docs,weights,nli)
        self.assertEqual(result['conflict'].tolist(),[[1,0,5]])
        self.assertEqual(len(result['neutral']),0)
        ambiguous = label(pairs,docs,weights,lambda rows: np.tile([.5,.1,.4],(len(rows),1)))
        self.assertFalse(any(len(arr) for arr in ambiguous.values()))

    def test_exclusion_gradient_and_identity_control(self):
        torch.manual_seed(30)
        records = [(['worker'],f'a train caption {i}',torch.randn(12)) for i in range(100)]
        records[11]=records[2]
        data = build_index(records,readout=False)
        bank = FilterBank(dict(data,sha='0b'*32),'cpu')
        mapper = EvidenceMapper(MappingNetwork(2,12,3,16,num_layers=1,num_heads=2,k=5),bank)
        idx = torch.tensor([0,5])
        q = bank.normal[idx]
        near = bank.neighbors(q,idx)
        self.assertFalse((near//5==idx[:,None]//5).any())
        self.assertNotIn(11,near[0].tolist())
        mem, prompts = mapper.prepare(bank,q,near)
        self.assertEqual(mem.probs.shape,(2,7,3))
        out = mapper(q,mem)
        out.square().mean().backward()
        self.assertGreater(mapper.scorer[0].weight.grad.norm().item(),0)
        mapper.zero_grad()
        tables=[torch.tensor([[1,0,5]]),torch.tensor([[3,4,6]])]
        mapper.auxiliary(bank,tables,4).backward()
        self.assertGreater(mapper.scorer[-1].weight.grad.norm().item(),0)
        mapper.eval()
        mapper.disabled = True
        off,words = mapper.prepare(bank,q,near)
        self.assertEqual(words,[['worker'],['worker']])
        torch.testing.assert_close(mapper(q,off),mapper.base(q,off.base))
        self.assertFalse(off.bias.any())

    def test_conservative_veto(self):
        nouns = [['dog','boy']]*3 + [['dog']]*4
        ids = list(range(7))
        self.assertEqual(hard_filter(nouns,ids,None,[True]*3+[False]*4),['dog'])
        self.assertEqual(hard_filter(nouns,ids,None,[True]*2+[False]*5),['dog','boy'])
        self.assertEqual(hard_filter(nouns,ids,['missing','boy'],[True]*7),['missing'])

    def test_eval_uses_seven_released_inputs_and_preserves_control(self):
        torch.manual_seed(5)
        rows = [(['runner'],f'runner in a race {i}',torch.randn(12)) for i in range(100)]
        bank = FilterBank(dict(build_index(rows,readout=False),sha='11'*32),'cpu')
        model = torch.nn.Module()
        model.mapping_network = EvidenceMapper(MappingNetwork(2,12,3,16,num_layers=1,num_heads=2,k=5),bank)
        out = Path(self.enterContext(TemporaryDirectory()))
        path = out/'weights.pt'
        torch.save(model.state_dict(),path)
        fake = [('a.jpg',torch.randn(12),['unseen']*5)]
        def encode(model,tok,q,memory,prompts,prefixes):
            self.assertEqual(prefixes,[[]])
            return model.mapping_network(q,memory),[3]
        self.enterContext(patch.object(consensus_run,'encode',side_effect=encode))
        self.enterContext(patch.object(consensus_run,'greedy',return_value=['a runner']))
        self.enterContext(patch.object(consensus_run,'Path',side_effect=lambda s:
                                       out if s=='annotations/flickr30k' else Path(s)))
        released = {'a.jpg':([11,10,9,8,7,6,5],['runner'])}
        stub = self.enterContext(patch.object(consensus_run,'released_inputs',return_value=released))
        for split,off in [('val',False),('val',True),('test',False)]:
            (out/(split+'_captions_ViT-B32.pickle')).write_bytes(pickle.dumps(fake))
            args=SimpleNamespace(checkpoint=path,split=split,out_dir=out,bs=1,debug=False,
                                 disc=True,repair=False,no_evidence=off,device='cpu',released_base=split=='test')
            consensus_run.evaluate(args,bank,model,None)
            row,=json.loads((out/'flickr30k_generated_captions.json').read_bytes())
            self.assertEqual(len(row['disc_probs']),7)
            self.assertEqual(row['filter_enabled'],not off)
            if off:
                self.assertEqual(row['attention_bias'],[0.]*5)
            if split=='test':
                self.assertEqual(row['released_soft_rows'],[11,10,9,8,7])
                self.assertEqual(row['train_rows'],released['a.jpg'][0])
        stub.assert_called_once_with(bank,['a.jpg'],count=7)
