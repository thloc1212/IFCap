import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ClipCap import MappingNetwork
import molab
from reliance import (Pair, contexts, clean_loss, encode, options, reliance_loss,
                      targeted_scores)
from reliance_train import batch_loss


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping_network = MappingNetwork(2, 12, 3, 16, num_layers=1, num_heads=2)
        self.gpt = GPT2LMHeadModel(GPT2Config(n_embd=16, n_head=2, n_layer=1, vocab_size=32))

    def word_embed(self, ids):
        return self.gpt.transformer.wte(ids)


class RelianceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(30)
        self.model = Tiny().eval()
        self.q = torch.randn(2, 12)
        self.rt = torch.randn(2, 5, 12)
        self.bank = {n: torch.randn(12) for n in ["dog", "cat", "something"]}
        self.prompts = [["man", "dog"], ["cat"]]
        self.pairs = [Pair(0, "dog", "cat", 1, "hard"), Pair(1, "dog", "cat", 0, "soft")]
        self.args = self.q, self.rt, self.prompts, self.pairs, self.bank
        self.y = [[0, 7, 6], [7, 8]]
        self.tok = type("Tok", (), {"encode": lambda self, s: [ord(c) % 32 for c in s]})()

    def test_paired_contexts(self):
        q, rt, prompts = contexts(*self.args)
        torch.testing.assert_close(q, self.q.repeat(3, 1))
        torch.testing.assert_close(rt[::2], self.rt[:1].repeat(3, 1, 1))
        torch.testing.assert_close(rt[1::2, :-1], self.rt[1:, :-1].repeat(3, 1, 1))
        self.assertEqual(prompts[::2], [["man", name] for name in ("dog", "something", "cat")])
        self.assertEqual(prompts[1::2], [[], [], []])
        for i, name in enumerate(("dog", "something", "cat")):
            torch.testing.assert_close(rt[2*i+1, -1], self.bank[name])
        pairs = options("A dog sees two cats.", {"dog", "cat"}, [5, 7], {"dog": 7})
        self.assertNotIn("cat", pairs[0][2])

    def test_ce_and_target_alignment(self):
        m = self.model
        ce = clean_loss(m, self.tok, self.q, self.rt, self.prompts, self.y)
        x, lengths = encode(m, self.tok, self.q, self.rt, self.prompts, self.y)
        losses = []
        for i, y in enumerate(self.y):
            n = int(lengths[i])
            labels = torch.tensor([[-100]*(n-len(y))+y])
            losses.append(m.gpt(inputs_embeds=x[i:i+1, :n], labels=labels).loss * len(y))
        torch.testing.assert_close(ce, sum(losses)/5)
        views = contexts(*self.args)
        scores = targeted_scores(m, self.tok, *views, self.y, self.pairs)
        for i, pair in enumerate(self.pairs * 3):
            q, rt, h = (v[i:i+1] for v in views)
            y = self.y[pair.row]
            e, _ = encode(m, self.tok, q, rt, h, [y[:pair.pos]])
            true = m.gpt(inputs_embeds=e).logits[0, -1].log_softmax(-1)[y[pair.pos]]
            torch.testing.assert_close(scores[i//2][i%2], true)

    def test_gradient_direction(self):
        a, b, c = [torch.tensor([v], requires_grad=True) for v in (-1., -1., -2.)]
        sum(reliance_loss(a, b, c)).backward()
        self.assertLess(a.grad, 0)
        self.assertLess(c.grad, 0)
        self.assertIsNone(b.grad)
        self.model.train()
        total, *_ = batch_loss(self.model, self.tok, self.q, self.rt, self.prompts,
                               self.y, self.pairs, self.bank, .1)
        total.backward()
        self.assertTrue(self.model.training)
        self.assertGreater(self.model.mapping_network.linear.weight.grad.norm(), 0)
        self.assertGreater(self.model.gpt.lm_head.weight.grad.norm(), 0)

    def test_only_mapping_receives_auxiliary_gradients(self):
        m = self.model.train()
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                m.zero_grad(set_to_none=True)
                with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16, cache_enabled=False):
                    total, ce, use, resist = batch_loss(
                        m, self.tok, self.q, self.rt, self.prompts, self.y, self.pairs, self.bank, .01)
                gpt = list(m.gpt.parameters())
                aux = torch.autograd.grad(use + resist, [*gpt, m.mapping_network.linear.weight],
                                          allow_unused=True, retain_graph=True)
                self.assertTrue(all(t is None for t in aux[:-1]))
                self.assertGreater(aux[-1].norm().item(), 0)
                expected = torch.autograd.grad(ce, gpt, retain_graph=True)
                total.backward()
                for param, grad in zip(gpt, expected):
                    torch.testing.assert_close(param.grad, grad, rtol=0, atol=0)
                self.assertGreater(m.gpt.lm_head.weight.grad.norm(), 0)

    def test_mapping_only_settings(self):
        flags = molab.reliance_flags()
        self.assertEqual([float(flags[flags.index(k)+1]) for k in
                          ("--weight", "--gpt_lr", "--mapping_lr")], [.01, 2e-5, 2e-5])
        rows = [{"prediction": p} for p in (" dog dog dog dog dog", "A dog.", "", "a a")]
        self.assertEqual(molab.repetition_stats(rows), {"images": 4, "repeat5": 1, "single_word_loop": 2})

    def test_selection_and_probe(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(molab, "LOCAL", True), \
                patch.object(molab, "RUNS", Path(tmp)), patch.object(molab, "push"), \
                patch.object(molab, "restore", side_effect=AssertionError("Full state retired")), \
                patch.object(molab, "frozen_base", side_effect=AssertionError("No baseline weights")):
            run = Path(tmp)/"flickr30k/srr-1stage-01"
            run.mkdir(parents=True)
            molab.write_json(run/"config.json", {"srr": {}})
            (run/"best.pt").write_bytes(b"student")
            def probe(script, flags):
                self.assertNotIn("--base", flags)
                self.assertEqual(script, "reliance_probe.py")
                self.assertEqual(flags[flags.index("--student")+1], str(run/"best.pt"))
                molab.write_json(run/"validation-stress.json", {"srr":{"hard":{"metrics":{"images":3}}}})
            with patch.object(molab, "execute", side_effect=probe), \
                    patch.object(molab, "evaluate", side_effect=[{"CIDEr":64}, {"CIDEr":62}]) as ev:
                molab.write_json(run/"best.json", {"epoch":2,"history":[1,2]})
                with self.assertRaises(SystemExit):
                    molab.compare_flickr(run)
                ev.assert_not_called()
                molab.write_json(run/"best.json", {"epoch":2,"history":list(range(molab.SRR_EPOCHS))})
                molab.compare_flickr(run)
                self.assertEqual(ev.call_count, 2)
                self.assertEqual(ev.call_args.args[0].epoch, 2)
                report = json.loads((run/"comparison.json").read_bytes())
                self.assertEqual(report["delta_vs_repro_02"]["CIDEr"], -1)
                self.assertEqual(report["validation_stress"]["srr"]["hard"]["images"], 3)
