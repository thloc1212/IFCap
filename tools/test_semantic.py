"""Offline checks for the shared adapter and its Molab lifecycle."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import assets
import molab
import fidf
from semantic import (SemanticAdapter, load_bank, retrieval_recall,
                      semantic_loss, train_views)
from utils import noise_injection


class SemanticTests(unittest.TestCase):
    def test_idf_scores_and_alignment(self):
        a, b, c = map(fidf.tokenize, ["Bright kite above trees!", "Dark kite above trees.",
                                     "a kite for sale"])
        w = fidf.idf([a, b, c])
        self.assertGreater(w["bright"], w["kite"])
        self.assertEqual(fidf.fidf([], [], w), 0.)
        self.assertEqual(fidf.fidf(a, a + a, w), 1.)
        left, right, score, _ = fidf.align(a, b, w, .65)
        self.assertEqual((left, right, score), (("bright",), ("dark",), 1.))
        self.assertLess(fidf.fidf(a, b, w), score)
        self.assertIsNone(fidf.align(a, a[::-1], w, .65))
        self.assertIsNone(fidf.align(a, c, w, .65))

    def test_weighted_differences_and_context_deduplication(self):
        rows = [(.8, .7, 0, 1, ("x",)), (.9, .8, 0, 2, ("y",)),
                (.7, .6, 3, 4, ("y",)), (.7, .6, 5, 6, ("z",))]
        self.assertEqual(fidf.independent(rows), [(0, 2, .9), (5, 6, .7)])
        axis, agreement = fidf.aggregate(np.eye(2), [.75, .25])
        np.testing.assert_allclose(axis, fidf.unit(np.array([3., 1.])))
        self.assertAlmostEqual(agreement, 0.)
        samples = [(1., .8, 2*i, 2*i+1, (i,)) for i in range(6)]
        f = np.tile(np.eye(2), (6, 1))
        for x, y, vectors in [("skate", "skating", f), ("east", "west", f.copy())]:
            if x == "east":
                vectors[:6] *= -1
            self.assertFalse(list(fidf.estimate({((x,), (y,)): samples}, vectors, fidf.SETTINGS)))

    def test_mine_real_vectors_by_row_and_verify_cache(self):
        records = [([], f"flying {color} kite near tower{i} today", torch.eye(2, 512)[j])
                   for i in range(6) for j, color in enumerate(("amber", "silver"))]
        records.append(records[0])
        report, arrays = fidf.build(records)
        k = next(i for i, p in enumerate(report["pairs"])
                 if p["left"] == "amber" and p["right"] == "silver")
        self.assertEqual(report["pairs"][k]["contexts"], 6)
        self.assertEqual(report["unique"], 12)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "fidf.npz"
            np.savez_compressed(path, **arrays)
            report["sha256"] = molab.digest(path)
            molab.write_json(folder / "fidf.json", report)
            digest = fidf.text_digest(r[1] for r in records)
            targets, axes = load_bank(folder, digest, len(records))
            self.assertEqual(targets[:, k].tolist(), [1, -1]*6 + [1])
            torch.testing.assert_close(axes[k], F.normalize(torch.tensor([[1., -1.]+[0.]*510]))[0])
            first, _ = load_bank(folder, digest, 2, smoke=True)
            torch.testing.assert_close(first, targets[:2])
            with self.assertRaisesRegex(ValueError, "order"):
                load_bank(folder, "bad", len(records))
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_bank(folder, digest, len(records))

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
        with patch("semantic_run.clip_text", return_value=text):
            result = diagnostic(rows, torch.eye(2), torch.eye(2).flip(0), None)
        self.assertEqual(result["images"], 2)
        self.assertEqual(result["raw"]["R@1"], 100.)
        self.assertEqual(result["adapted"]["R@1"], 0.)

    def test_missing_bank_aborts_resume(self):
        names = {"epoch-001.ok", "epoch-001.pt", "epoch-001.json", "fidf.json"}
        with self.assertRaisesRegex(SystemExit, "Missing F_IDF"):
            molab.ensure_fidf(None, names, None)

    def test_resume_selection_and_test_only_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "flickr30k/semantic-02"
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
                if script == "fidf.py":
                    self.assertEqual(flags, ["--out_dir", str(run)])
                    calls.append("mine")
                    path = run / "fidf.npz"
                    path.write_bytes(b"mine")
                    molab.write_json(run / "fidf.json", {"sha256": molab.digest(path), "directions": 2})
                    return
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
                if cmd[-1] == "--full":
                    return molab.write_json(Path(cmd[-2]), {"images": 1000,
                        "scores_x100": dict.fromkeys(molab.benchmarks.METRICS, 50)})
                path = Path(cmd[-1])
                molab.write_json(path, {"scores_x100": {"CIDEr": 61 if path.parent.name == "epoch-001" else 50}})

            self.enterContext(patch.object(molab, "execute", side_effect=execute))
            self.enterContext(patch.object(molab.subprocess, "run", side_effect=score))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                molab.main()
            molab.main()
            molab.main()
            self.assertEqual(calls, ["mine", "train1", "val", "train2", "val", "test"])
            result = json.loads((run/"comparison.json").read_bytes())
            self.assertEqual(result["best_validation_representation"]["epoch"], "epoch-001")
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(sorted(p.name for p in run.glob("*.pt")), ["best.pt", "epoch-002.pt"])
            self.assertTrue((run/"COMPLETE.json").is_file())
