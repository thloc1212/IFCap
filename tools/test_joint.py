"""Local tests for joint training. No Drive or model downloads."""
from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ClipCap import MappingNetwork
from cpul import candidates, objective
from joint import (MAX_MIX, Vocabulary, attach, caption_loss, mixed_inputs, retrieve,
                   unique_rows)
from joint_train import check_gradients, build_optimizer
import molab
from training_state import restore_epoch, save_epoch


class Tokenizer:
    def encode(self, text):
        return {"There are": [1, 2], " in image.": [3, 4, 5], ",": [6],
                " something": [7], " dog": [8], " sled": [9, 10]}[text]

    def __call__(self, texts, **kwargs):
        return {"input_ids": [self.encode(s) for s in texts]}


class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gpt = GPT2LMHeadModel(GPT2Config(n_embd=32, n_head=2, n_layer=1, vocab_size=32))
        self.mapping_network = MappingNetwork(2, 512, 3, 32, num_layers=1, num_heads=2)
        attach(self, F.normalize(torch.randn(2, 512)))
        # The real predictor is sized for GPT-2 Base. Adapt it for this tiny decoder.
        self.utility.trunk[0] = torch.nn.Linear(512 * 2 + 32 + 6, 256)

    def word_embed(self, tokens):
        return self.gpt.transformer.wte(tokens)


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = Student()
        self.vocab = Vocabulary(Tokenizer(), [["dog", "sled"]])
        self.groups = [candidates([["dog", "sled"]] * 3 + [[]] * 4),
                       candidates([["dog"]] + [[]] * 6), []]
        self.anchors = [["dog", "sled"], [], []]
        self.q = F.normalize(torch.randn(3, 512))
        self.r = torch.randn(3, 5, 512)
        self.targets = [[0, 10, 11], [11, 14], [9]]

    def inputs(self, labels=True):
        return mixed_inputs(self.model, self.vocab, self.q, self.r, self.groups, self.anchors,
                            self.targets if labels else None)

    def test_leakage_filter_and_query(self):
        rows = [([], s, None) for s in ["DOG  in Snow", "dog in snow  ", " DOG IN snow"]]
        self.assertEqual(len(unique_rows(rows)), 1)
        bank = F.normalize(torch.randn(20, 10))
        ids = torch.tensor([0, 9, 15])
        idx = retrieve(bank[ids], bank, ids)
        self.assertEqual(idx.shape, (3, 7))
        self.assertFalse((idx == ids[:, None]).any())
        self.assertTrue(torch.equal(idx, (bank[ids] @ bank.T).topk(8).indices[:, 1:]))

    def test_template_padding_and_train_eval_parity(self):
        self.model.eval()
        inputs, labels, weights, gates = self.inputs()
        prefix, _, eval_w, _ = self.inputs(False)
        torch.testing.assert_close(weights, eval_w)
        torch.testing.assert_close(weights.sum(1), torch.ones(3))
        self.assertEqual(weights[2, 0].item(), 1.)
        self.assertTrue(((gates >= 0) & (gates <= MAX_MIX)).all())
        baselines = []
        for i, y in enumerate(self.targets):
            ids, owners = self.vocab.prompt(self.groups[i], self.anchors[i])
            n = 3 + len(ids)
            torch.testing.assert_close(prefix[i, :n], inputs[i, :n])
            self.assertEqual(labels[i, labels[i] != -100].tolist(), y)
            untouched = torch.tensor(owners) < 0
            torch.testing.assert_close(inputs[i, 3:n][untouched],
                                       self.model.word_embed(torch.tensor(ids))[untouched])
            emb = inputs[i:i+1, :n+len(y)]
            target = torch.tensor([[-100] * n + y])
            baselines.append(self.model.gpt(inputs_embeds=emb, labels=target).loss * len(y))
        expected = sum(baselines) / sum(map(len, self.targets))
        torch.testing.assert_close(caption_loss(self.model, inputs, labels), expected)

    def test_caption_path_and_resume(self):
        args = SimpleNamespace(gpt_lr=2e-6, mapping_lr=1e-5, utility_lr=1e-4)
        opt, sched = build_optimizer(self.model, args, 20)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        state = self.model, opt, sched, scaler
        self.assertEqual(set(self.model.parameters()), {p for g in opt.param_groups for p in g["params"]})
        before = {k: p.detach().clone() for k, p in self.model.named_parameters()}
        with torch.autocast("cpu", dtype=torch.bfloat16):
            inputs, labels, _, _ = self.inputs()
            ce = caption_loss(self.model, inputs, labels)
        check_gradients(ce, self.model)
        aux = objective(self.model.utility(torch.randn(3, 1062)), torch.randn(3, 2))
        (ce + .1 * aux).backward()
        self.assertGreater(self.model.utility.head.weight.grad[1].norm().item(), 0)
        opt.step()
        sched.step()
        for branch in ("gpt.", "mapping_network.crossatt.", "mapping_network.linear.", "utility."):
            self.assertTrue(any(not torch.equal(p, before[k]) for k, p in self.model.named_parameters()
                                if k.startswith(branch)))
        self.assertFalse(self.model.noun_vectors.requires_grad)
        with tempfile.TemporaryDirectory() as tmp, patch("training_state.subprocess.run"):
            save_epoch(tmp, 1, ce.item(), *state)
            expected = self.inputs()[0]
            with torch.no_grad():
                self.model.utility.head.weight.zero_()
                self.model.noun_vectors.zero_()
            restored = restore_epoch(Path(tmp)/"epoch-001.pt", *state)
            self.assertEqual(restored, 1)
            torch.testing.assert_close(self.inputs()[0], expected)

    def test_compare_joint_one_winner_and_both_references(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(molab, "LOCAL", True), \
                patch.object(molab, "push"), patch.object(molab, "RUNS", Path(tmp)):
            root = Path(tmp) / "flickr30k"
            run = root / "cpul-joint-01"
            run.mkdir(parents=True)
            molab.write_json(run / "config.json", {"joint": {}})
            for name, epoch, score in [("repro-02", 17, 63), ("cpul-01", 4, 60)]:
                folder = root / name
                folder.mkdir()
                molab.write_json(folder/"comparison.json",
                                 {"best_epoch": epoch, "test": {str(epoch): {"scores_x100": {"CIDEr": score}}}})
            molab.write_json(run/"best.json", {"epoch": 3, "history": list(range(10))})
            flags = molab.validation_flags("flickr30k", "student", run, joint=True)
            self.assertIn("--joint", flags)
            self.assertNotIn("--cpul_head", flags)
            self.assertEqual(flags[flags.index("--weight_path")+1], "student")
            with patch.object(molab, "evaluate", side_effect=[{"CIDEr": 64}, {"CIDEr": 61}]) as ev:
                molab.compare_flickr(run)
                self.assertEqual(ev.call_count, 2)
                self.assertEqual(ev.call_args.args[0].epoch, 3)
                self.assertFalse(ev.call_args.args[0].full)
            report = json.loads((run/"comparison.json").read_bytes())
            self.assertEqual(report["delta_vs_repro_02"]["CIDEr"], -2)
            self.assertEqual(report["delta_vs_cpul_01"]["CIDEr"], 1)


if __name__ == "__main__":
    unittest.main()
