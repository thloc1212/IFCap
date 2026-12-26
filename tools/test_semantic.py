"""Offline checks for the shared adapter and its Molab lifecycle."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import assets
import molab
from semantic import (PAIRS, SemanticAdapter, labels, retrieval_recall,
                      semantic_loss, train_views)
from utils import noise_injection


class SemanticTests(unittest.TestCase):
    def test_labels_are_directional_and_skip_conflicts(self):
        y = labels(["A red shirt and a dog", "A blue shirt with a cat",
                    "red shirt and blue shirt", "dog chasing a man",
                    "man chasing a dog", "two dogs walking", "hotdog"])
        for kind, a, b, i, j in [("color", "red shirt", "blue shirt", 0, 1),
                                  ("object", "dog", "cat", 0, 1),
                                  ("relation", "dog chasing a man", "man chasing a dog", 3, 4)]:
            k = PAIRS.index((kind, a, b))
            self.assertEqual((y[i, k].item(), y[j, k].item()), (1, -1))
        # Both colors occur, but "shirt" still contrasts with "jacket".
        self.assertEqual(y[2, PAIRS.index(("color", "red shirt", "blue shirt"))], 0)
        self.assertEqual(y[2, PAIRS.index(("object", "shirt", "jacket"))], 1)
        self.assertFalse(y[6].any())
        self.assertTrue(y[5, PAIRS.index(("count", "two dogs", "three dogs"))])
        self.assertTrue(y[5, PAIRS.index(("action", "walking", "running"))])

    def test_noise_unchanged_and_auxiliary_gradient(self):
        adapter = SemanticAdapter(12)
        x = torch.randn(6, 12)
        axes = F.normalize(torch.randn(3, 12), dim=-1)
        targets = torch.ones(6, 3)
        torch.manual_seed(121)
        a = noise_injection(x, .016, x.device)
        b = noise_injection(x, .016, x.device)
        torch.manual_seed(121)
        with patch("semantic.noise_injection", wraps=noise_injection) as draws:
            q, loss, hits, n = train_views(adapter, x, targets, axes, .016, .04)
        self.assertEqual(draws.call_count, 2)
        torch.testing.assert_close(q, adapter(a))
        torch.testing.assert_close(q.norm(dim=-1), torch.ones(6))
        self.assertLess((a - q).norm(dim=-1).max().item(), .21)
        expected = F.relu(.04 - torch.minimum(adapter(a) @ axes.T, adapter(b) @ axes.T))
        torch.testing.assert_close(loss, expected.mean())
        self.assertEqual(n.item(), 18)
        loss.backward()
        self.assertGreater(adapter.delta[-1].weight.grad.norm().item(), 0.)
        copy = SemanticAdapter(12)
        copy.load_state_dict(adapter.state_dict(), strict=True)
        torch.testing.assert_close(copy(a), q)

    def test_no_labels_and_weakest_view(self):
        a, b = torch.tensor([[.5, .1]]), torch.tensor([[-.2, .2]])
        axes = torch.eye(2)
        loss, _, n = semantic_loss(a, b, torch.zeros_like(a), axes, .04)
        self.assertEqual((loss.item(), n.item()), (0., 0))
        loss, hits, n = semantic_loss(a, b, torch.tensor([[1, 0]]), axes, .04)
        self.assertAlmostEqual(loss.item(), .24)
        self.assertEqual((hits.item(), n.item()), (0, 1))

    def test_retrieval_counts_all_five_captions(self):
        q = torch.eye(3)
        owners = torch.tensor([2, 0, 1, 2, 0, 1])
        self.assertEqual(retrieval_recall(q, q[owners], owners), {"R@1": 100., "R@5": 100.})
        self.assertEqual(retrieval_recall(q, q[owners].roll(1, 1), owners)["R@1"], 0.)

    def test_caption_targets_match_full_gpt_projection(self):
        from types import SimpleNamespace
        from transformers import GPT2Config, GPT2LMHeadModel
        from semantic_run import caption_loss
        gpt = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_layer=1, n_embd=16,
                                        n_head=2, eos_token_id=31)).eval()
        model = SimpleNamespace(gpt=gpt, word_embed=gpt.transformer.wte,
                                mapping_network=lambda x, rt: x)
        q = torch.randn(2, 2, 16)
        ids = torch.tensor([[2, 3, 4, 5, 6], [3, 8, 7, 0, 0]])
        mask = torch.tensor([[1]*7, [1]*5 + [0]*2])
        y = torch.tensor([[0, 0, 0, 4, 5, 6, 0], [0, 0, 8, 7, 0, 0, 0]])
        logits = gpt(inputs_embeds=torch.cat((q, model.word_embed(ids)), 1),
                     attention_mask=mask).logits
        expected = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=0)
        torch.testing.assert_close(caption_loss(model, q, ids, y, mask, None), expected)

    def test_validation_diagnostic_keeps_references_out_of_query(self):
        from semantic_run import diagnostic
        rows = [("a", None, ["a dog", "a dog on grass"]), ("b", None, ["a cat", "a cat"])]
        text = torch.eye(2).repeat_interleave(2, dim=0)
        axes = torch.zeros(len(PAIRS), 2)
        axes[PAIRS.index(("object", "dog", "cat"))] = torch.tensor([1., -1.])
        with patch("semantic_run.clip_text", return_value=text), patch("semantic_run.directions", return_value=axes):
            result = diagnostic(rows, torch.eye(2), torch.eye(2).flip(0), None)
        self.assertEqual(result["phrases_with_consensus"], 2)
        self.assertEqual(result["raw"]["contrast_accuracy"], 100.)
        self.assertEqual(result["adapted"]["contrast_accuracy"], 0.)
        self.assertEqual(result["by_type"]["object"], {"pairs": 2, "raw": 100., "adapted": 0.})
        self.assertIsNone(result["by_type"]["relation"]["raw"])

    def test_resume_selection_and_test_only_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "flickr30k/semantic-01"
            for folder in ("retrieved_sentences", "retrieved_entity"):
                p = root / "annotations" / folder / molab.flickr_val.NAME
                p.parent.mkdir(parents=True)
                p.touch()
            (root/"inference_result").mkdir()
            (root/"inference_result/FLICKR-indomain_generated_captions.json").write_text("[]")
            self.enterContext(patch.multiple(molab, RUNS=root, DATA=root, HOME=root, LOCAL=True))
            self.enterContext(patch.object(assets, "LOCAL", True))
            self.enterContext(patch.object(molab, "setup_data"))
            self.enterContext(patch.object(molab, "revision", return_value="offline"))
            self.enterContext(patch.dict(os.environ))
            self.enterContext(patch.dict(molab.EPOCHS, flickr30k=2))
            self.enterContext(patch.object(molab.flickr_val, "check_predictions"))
            self.enterContext(patch.object(sys, "argv", ["molab.py", "auto", "flickr30k", run.name, "--semantic"]))
            calls = []

            def execute(script, flags, output=None):
                self.assertIn("--semantic", flags)
                self.assertNotIn("--binding", flags)
                if script == "main.py":
                    self.assertEqual(flags[flags.index("--noise_variance")+1], "0.016")
                    self.assertEqual(flags[flags.index("--bs")+1], "256")
                    if "--smoke" in flags:
                        return
                    e = 1 + int("--resume_state" in flags)
                    calls.append(f"train{e}")
                    if e == 2:
                        self.assertEqual(flags[flags.index("--resume_state")+1], str(run/"epoch-001.pt"))
                    path = run / f"epoch-{e:03d}.pt"
                    torch.save({"model": {"adapter.gate": torch.tensor(e)}}, path)
                    path.with_suffix(".json").write_text("{}")
                    molab.sync_epoch(path)
                    if e == 1:
                        raise RuntimeError("interrupted")
                    return
                self.assertEqual(script, "validation.py")
                self.assertEqual(flags[flags.index("--K")+1], "3")
                dest = Path(flags[flags.index("--out_path")+1])
                weight = Path(flags[flags.index("--weight_path")+1])
                if "val_captions.json" in flags[flags.index("--path_of_val_datasets")+1]:
                    calls.append("val")
                    molab.write_json(dest/"representation.json", {"epoch": dest.name})
                else:
                    calls.append("test")
                    self.assertEqual(weight, run/"best.pt")
                    self.assertEqual(torch.load(weight, weights_only=True)["adapter.gate"].item(), 1)
                molab.write_json(dest/"flickr30k_generated_captions.json", [{"prediction": "A dog."}])

            def score(cmd, **kwargs):
                path = Path(cmd[-1])
                molab.write_json(path, {"scores_x100": {"CIDEr": 61 if path.parent.name == "epoch-001" else 50}})

            self.enterContext(patch.object(molab, "execute", side_effect=execute))
            self.enterContext(patch.object(molab.subprocess, "run", side_effect=score))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                molab.main()
            molab.main()
            molab.main()
            self.assertEqual(calls, ["train1", "val", "train2", "val", "test"])
            result = json.loads((run/"comparison.json").read_bytes())
            self.assertEqual(result["best_validation_representation"]["epoch"], "epoch-001")
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(sorted(p.name for p in run.glob("*.pt")), ["best.pt", "epoch-002.pt"])
            self.assertTrue((run/"COMPLETE.json").is_file())
