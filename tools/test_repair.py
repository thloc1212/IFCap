"""CPU tests for masked query recovery, word evidence and split isolation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ClipCap import MappingNetwork
from consensus import build_index, unit
from repair import context_features, RepairBank, RepairMapper, LOCAL
import molab


class RepairTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(45)
        rows = [([], f"people on a field with {i%8} animals by house {i}", torch.randn(12))
                for i in range(100)]
        rows.append(([], rows[0][1].upper()+".", rows[0][2]))
        data = build_index(rows, readout=False)
        data["sha"] = "03"*32
        self.bank = RepairBank(data, "cpu")

    def test_context_fidf_excludes_self_and_tested_word(self):
        # First two rows: duplicate 1 within one caption is a single vote.
        # Row three provides context 2 without word 1. Others have only 1.
        x = torch.tensor([[[1, 1, 2], [1, 2, 3], [2, 4, 0]]+[[1, 0, 0]]*9])
        w = torch.tensor([0., 1., 2., 3., 4.])
        words, f, weights = context_features(x, w, torch.ones(1, LOCAL))
        self.assertEqual(words.shape, weights.shape)
        self.assertAlmostEqual(f[0, 0, 0, 1].item(), 10/11)
        self.assertAlmostEqual(f[0, 0, 0, 2].item(), (4/7)/11)
        self.assertAlmostEqual(f[0, 0, 0, 3].item(), (4/8)/11)
        self.assertAlmostEqual(f[0, 0, 0, 4].item(), (4/7)/(4/7+4/8))
        self.assertEqual(f[0, 3, 0, 2].item(), 0.)
        self.assertEqual(f[words.eq(0)].abs().sum().item(), 0.)

    def test_mask_is_by_type_and_inference_is_deterministic(self):
        bank = self.bank
        idx = torch.arange(4)
        q = bank.normal[idx]
        mem = bank.evidence(q, idx)
        self.assertFalse((bank.codes[mem.near] == bank.codes[idx,None]).any())
        self.assertFalse((mem.near[0] == 100).any())
        original = bank.seq[mem.near[:, :LOCAL], :mem.words.size(2)]
        self.assertTrue(((original != 0) & mem.words.eq(0)).any())
        for row, masked in zip(original, mem.words):
            for token in row.unique():
                self.assertEqual(masked[row==token].unique().numel(), 1)
        test = bank.evidence(q)
        torch.testing.assert_close(test.words, bank.evidence(q).words)
        torch.testing.assert_close(test.words, bank.seq[test.near[:, :LOCAL], :test.words.size(2)].long())

    def test_joint_gradients_and_exact_bypass(self):
        bank = self.bank
        idx = torch.arange(4)
        q = unit(torch.randn(4,12))
        memory = bank.evidence(q,idx)
        base = MappingNetwork(2,12,3,16,num_layers=1,num_heads=2)
        m = RepairMapper(base,bank,width=16)
        for mixed in [False, True]:
            m.zero_grad()
            with torch.autocast("cpu",dtype=torch.bfloat16,enabled=mixed):
                features = m(q,memory)
            recover, verify = m.auxiliary(memory,bank.sets[idx],bank.normal[idx])
            self.assertTrue(torch.isfinite(recover+verify))
            self.assertTrue((m.last_gain > 0).all() and (m.last_gain < .5).all())
            torch.testing.assert_close(m.last_mass.sum(-1), torch.ones(4))
            task = features.square().mean()
            # The caption path alone reaches the recovery branch.
            grad = torch.autograd.grad(task,m.restore[-1].weight,retain_graph=True)[0]
            self.assertGreater(grad.norm().item(), 0.)
            (task+.1*recover+.05*verify).backward()
            for layer in (m.verify[-1], m.restore[-1], m.gate, m.window.qkv, base.linear):
                self.assertTrue(torch.isfinite(layer.weight.grad).all())
                self.assertGreater(layer.weight.grad.norm().item(), 0.)
        m.eval()
        m.disabled = True
        torch.testing.assert_close(m(q,memory), base(q,memory.base))

    def test_invalid_run_refused_before_training(self):
        for args in (["flickr30k","repair-01"], ["coco","repair-01","--repair"],
                     ["flickr30k","repro-02","--repair"]):
            with patch.object(sys,"argv",["molab.py","auto",*args]), \
                    patch.object(molab,"train") as train, self.assertRaises(SystemExit):
                molab.main()
            train.assert_not_called()
