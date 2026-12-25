"""Local CPUL tests, independent of Drive and pretrained weights."""
import json
import pickle
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import molab
from ClipCap import MappingNetwork
from cpul import (Entity, UtilityPredictor, calibrate, candidates, caption_nll, counterfactual,
                  objective, select, training_pool)
import cpul_train


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping_network = MappingNetwork(2, 512, 3, 16, num_layers=1, num_heads=2)
        self.gpt = GPT2LMHeadModel(GPT2Config(n_embd=16, n_head=2, n_layer=1, vocab_size=32))

    def word_embed(self, tokens):
        return self.gpt.transformer.wte(tokens)


class CPULTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = TinyModel().eval()
        self.q = torch.randn(2, 512)
        self.r = torch.randn(2, 5, 512)

    def test_pool_and_support(self):
        rows = [(["dog"], s, None) for s in ("A", "a ", "b", "c", "d", "e", "f", "b")]
        rt = {s.strip(): list("Abcde") for _, s, _ in rows}
        self.assertEqual(training_pool(rows, rt), [(6, [0, 7, 3, 4, 5])])
        items = candidates([["dog", "dog"], ["cat"], ["dog"], [], [], ["sky"], []])
        self.assertEqual(items[0].support, (True, False, True, False, False, False, False))
        self.assertEqual(select(items, torch.tensor([[-1., 3.], [0., 4.], [.1, -.1]]), 0), ["cat"])
        self.assertEqual(select(items, torch.zeros(3, 2), 0), [])

    def test_budget_calibration_is_global(self):
        groups = {i: candidates([["man", "hat"], ["man"], ["man"], [], []]) for i in [0, 1]}
        scores = {0: torch.tensor([[-.2, 0], [-.1, 0]]), 1: torch.tensor([[-.3, 0], [-.4, 0]])}
        threshold = calibrate(groups, scores)
        self.assertAlmostEqual(threshold, -.25)
        self.assertEqual(select(groups[0], scores[0], threshold), ["man", "hat"])
        self.assertEqual(select(groups[1], scores[1], threshold), [])

    def test_mask_and_residual(self):
        mapper = self.model.mapping_network
        original = mapper(self.q, self.r)
        mask = torch.zeros((2, 5), dtype=torch.bool)
        torch.testing.assert_close(mapper(self.q, self.r, retrieval_mask=mask), original)
        mask[0, 2] = True
        mask[1] = True
        soft, att = mapper(self.q, self.r, retrieval_mask=mask, return_attention=True)
        self.assertTrue(torch.isfinite(soft).all())
        self.assertTrue((att[mask] == 0).all())
        torch.testing.assert_close(att.sum(1), torch.tensor([1., 0.]))
        changed = self.r.clone()
        changed[mask] += 123
        torch.testing.assert_close(soft, mapper(self.q, changed, retrieval_mask=mask))
        torch.testing.assert_close(soft[:1], mapper(self.q[:1], self.r[:1, [0, 1, 3, 4]]))

    def test_loss_matches_unpadded_gpt_teacher_forcing(self):
        soft = self.model.mapping_network(self.q, self.r)
        prompts = [torch.tensor([1, 2, 3]), torch.tensor([1])]
        captions = [torch.tensor([0, 3]), torch.tensor([2, 1, 4, 5, 6])]
        actual = caption_nll(self.model, soft, prompts, captions)
        for i, (p, y) in enumerate(zip(prompts, captions)):
            emb = torch.cat([soft[i], self.model.word_embed(torch.cat([p, y]))])
            labels = torch.cat([torch.full((len(soft[i])+len(p),), -100), y])
            expected = self.model.gpt(inputs_embeds=emb[None], labels=labels[None]).loss
            torch.testing.assert_close(actual[i], expected)

    def test_four_cases_and_gradient_boundary(self):
        tok = SimpleNamespace(encode=lambda s: [len(s) % 32])
        items = [Entity("dog", (True,) * 5), Entity("cat", (False,) * 5)]
        self.model.train()
        with patch("cpul.caption_nll", side_effect=[torch.tensor([1., 3., 2., 3.]),
                                                   torch.tensor([4., 2., 4., 2.])]) as ce:
            x, y = counterfactual(self.model, tok, self.q, self.r, items, [[], ["man"]],
                                  [torch.tensor([3]), torch.tensor([0, 1])], self.q)
            torch.testing.assert_close(y, torch.tensor([[3., 1.], [-1., 0.]]))
            self.assertIs(ce.call_args_list[0].args[1], ce.call_args_list[1].args[1])
            self.assertFalse(self.model.training or x.requires_grad or y.requires_grad)
        predictor = UtilityPredictor()
        objective(predictor(torch.randn(2, 1798)), y).backward()
        self.assertTrue((predictor.head.weight.grad.abs().sum(1) > 0).all())
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_verified_cache_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(molab, "LOCAL", True):
            run = Path(tmp)
            args = SimpleNamespace(smoke=False, out_dir=tmp, epochs=2, device="cpu", bs=3,
                                   lr=.0003, resume_state=None)
            path = run / "labels-000.pt"
            torch.save((torch.randn(7, 1798).half(), torch.randn(7, 2)), path)
            molab.write_json(run / "labels.json", {"parts": {path.name: molab.digest(path)}, "count": 7})
            with patch("training_state.subprocess.run"), patch.object(cpul_train, "generate",
                                                                      side_effect=AssertionError):
                cpul_train.train(args)
                final = torch.load(run / "epoch-002.pt", weights_only=True)
                args.resume_state = run / "epoch-001.pt"
                cpul_train.train(args)
                restored = torch.load(run / "epoch-002.pt", weights_only=True)
                torch.testing.assert_close(final["model"], restored["model"], rtol=0, atol=0)
            path.write_bytes(b"interrupted")
            with self.assertRaises(SystemExit):
                cpul_train.labels(args, run)

    def test_interruption_between_real_counterfactual_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            rows = [([s], s, torch.randn(512)) for s in "abcdef"]
            data = run / "tiny.pickle"
            data.write_bytes(pickle.dumps(rows))
            rt = run / "rt.json"
            molab.write_json(rt, {s: [n for n in "abcdef" if n != s] for s in "abcdef"})
            args = SimpleNamespace(smoke=False, device="cpu", label_batch=2, language_model="tiny",
                                   rt_path=rt)
            self.enterContext(patch.object(molab, "LOCAL", True))
            self.enterContext(patch.multiple(cpul_train, CHUNK=3, TRAIN=data))
            self.enterContext(patch.object(cpul_train, "load_frozen", return_value=self.model))
            self.enterContext(patch.object(cpul_train.clip, "load", return_value=(self.model, None)))
            self.enterContext(patch.object(cpul_train, "encode_names", return_value=torch.randn(6, 512)))
            tok = self.enterContext(patch.object(cpul_train.AutoTokenizer, "from_pretrained")).return_value
            tok.encode.return_value = [1, 2]
            tok.side_effect = lambda rows, **kw: {"input_ids": [[3, 4] for _ in rows]}
            with patch.object(molab, "push", side_effect=[None, None, RuntimeError("interrupted")]):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    cpul_train.labels(args, run)
            self.assertEqual(list(json.loads((run / "labels.json").read_bytes())["parts"]),
                             ["labels-000.pt"])
            with patch.object(molab, "push") as push:
                restored = cpul_train.labels(args, run)
                self.assertEqual([call.args[1] for call in push.call_args_list],
                                 ["labels-001.pt", "labels.json"])
            self.assertEqual(len(restored), 2)
            for x, y in restored:
                self.assertTrue(torch.isfinite(x).all() and torch.isfinite(y).all())
            torch.testing.assert_close(restored, cpul_train.labels(args, run))

    def test_cpul_uses_only_validation_winner(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(molab, "LOCAL", True), \
                patch.object(molab, "push"), patch.object(molab, "RUNS", Path(tmp)):
            root = Path(tmp) / "flickr30k"
            run = root / "cpul-01"
            base = root / "repro-02"
            run.mkdir(parents=True)
            base.mkdir()
            molab.write_json(run / "config.json", {"cpul": molab.CPUL_BASE})
            molab.write_json(run / "best.json", {"epoch": 2, "history": list(range(20))})
            molab.write_json(base / "comparison.json",
                             {"best_epoch": 17, "test": {"17": {"scores_x100": {"CIDEr": 63}}}})
            with patch.object(molab, "frozen_base", return_value=base / "best.pt"):
                with self.assertRaises(ValueError):
                    molab.validation_flags("flickr30k", run / "best.pt", run, cpul=True)
                flags = molab.validation_flags("flickr30k", run / "best.pt", run, cpul=True,
                                               threshold=-.12)
                self.assertIn("--cpul_threshold", flags)
                self.assertNotIn("--entity_filtering", flags)
                self.assertIn("--cpul_head", flags)
                self.assertIn(str(base / "best.pt"), flags)
            with patch.object(molab, "evaluate", side_effect=[{"CIDEr": 64.5}, {"CIDEr": 62}]) as ev:
                molab.compare_flickr(run)
                self.assertEqual(ev.call_count, 2)
                self.assertEqual(ev.call_args.args[0].epoch, 2)
                self.assertFalse(ev.call_args.args[0].full)
                report = json.loads((run / "comparison.json").read_bytes())
                self.assertEqual(report["delta_vs_repro_02"]["CIDEr"], -1)


if __name__ == "__main__":
    unittest.main()
