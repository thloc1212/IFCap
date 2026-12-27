"""Offline tests for training-only F_IDF memory, attention and checkpoint selection."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import assets
import molab
from ClipCap import MappingNetwork
from consensus import build_index, CaptionBank, LocalMapper, pairwise_fidf, WindowAttention
from consensus_run import hard_prompts, released_inputs, swap_base, RELEASE_FILE
from fidf import fidf, idf, tokenize


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(34)
        captions = [f"A toy in frame {i} with pattern {i%7}" for i in range(140)]
        captions[2] = captions[0].upper() + "."
        captions[3] = "a toy toy"
        captions[4] = "!"
        rows = [(["toy"], s, torch.randn(12)) for s in captions]
        index = build_index(rows)
        index["sha"] = "01"*32
        self.bank = CaptionBank(index, "cpu")

    def test_consensus_and_no_target(self):
        bank = self.bank
        query = bank.normal[:1]
        memory = bank.evidence(query, torch.tensor([0]))
        ids = memory.near[0].tolist()
        self.assertEqual(len(set(ids)), 64)
        self.assertFalse(set(ids) & {0, 2, 4})
        torch.testing.assert_close(memory.base[0], bank.features[ids[:5]])
        docs = list(map(tokenize, bank.texts))
        weights = idf(docs)
        matrix = torch.tensor([[fidf(docs[i], docs[j], weights) for j in ids] for i in ids])
        torch.testing.assert_close(pairwise_fidf(bank.sets[memory.near], bank.idf)[0], matrix)
        center = matrix.sum(1).argmax()
        local = memory.local[0].tolist()
        self.assertEqual(local[0], ids[center])
        self.assertEqual(len(set(local)), 8)
        for j in local:
            self.assertGreaterEqual(matrix[center, ids.index(j)], matrix[center].topk(8).values[-1])
        for i, doc in enumerate(local):
            for j, word in enumerate(docs[doc]):
                support = sum(word in docs[r] for r in ids)/64
                self.assertEqual(memory.stats[0, i, j, 0].item(), support)
        self.assertEqual(hard_prompts(bank, memory.near), [["toy"]])
        self.assertEqual(bank.retrieve(query)[0, 0], 0)

    def test_released_prompts_only(self):
        bank = self.bank
        ids = ["a", "b"]
        caps = {k: bank.texts[i:i+7] for k, i in zip(ids, [24, 50])}
        counts = {"a": [[4, "dog"], [3, "stick"], [2, "lake"]], "b": [[2, "ball"]]}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for folder, content in (("retrieved_entity", counts), ("retrieved_sentences", caps)):
                (root / folder).mkdir()
                (root / folder / RELEASE_FILE).write_text(json.dumps(content))
            with self.assertRaises(ValueError):
                released_inputs(bank, ["b"], root)
            release = released_inputs(bank, ids, root)
        mem = bank.evidence(bank.normal[:2])
        new, hard = swap_base(bank, mem, release, ["b", "a"])
        self.assertEqual(hard, [[], ["dog", "stick"]])
        torch.testing.assert_close(new.base, torch.stack([bank.features[50:55], bank.features[24:29]]))
        for field in ("near", "local", "sentences", "words", "stats"):
            self.assertIs(getattr(mem, field), getattr(new, field))

    def test_window_radius_and_padding(self):
        window = WindowAttention(16, 4)
        x = torch.randn(2, 8, 16, requires_grad=True)
        valid = torch.arange(8)[None] < torch.tensor([[5], [8]])
        y = window(x, valid)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(y[~valid].abs().sum().item(), 0.)
        y[0, 3].square().sum().backward()
        # Positions 1 to 4 are visible; 0, padding and every other sentence are invisible.
        self.assertTrue((x.grad[0, 1:5].norm(dim=-1) > 0).all())
        self.assertEqual(x.grad[0, 0].norm().item(), 0.)
        self.assertEqual(x.grad[0, 5:].norm().item(), 0.)
        self.assertEqual(x.grad[1].norm().item(), 0.)

    def test_gradients_mixed_precision_and_bypass(self):
        bank = self.bank
        base = MappingNetwork(2, 12, 3, 16, num_layers=1, num_heads=2)
        layer = LocalMapper(base, bank, output=16, width=16)
        q = bank.normal[:3].clone()
        evidence = bank.evidence(q, torch.arange(3))
        for amp in (False, True):
            layer.zero_grad()
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                out = layer(q, evidence)
                out.square().mean().backward()
            for m in (layer.stats, layer.gate, layer.window.qkv, layer.cross.out_proj, base.linear):
                self.assertGreater(m.weight.grad.norm().item(), 0)
            torch.testing.assert_close(layer.last_mass.sum(1), torch.ones(3), atol=.01, rtol=.01)
        layer.disabled = True
        torch.testing.assert_close(layer(q, evidence), base(q, evidence.base))
        torch.testing.assert_close(q, bank.normal[:3])

    def test_molab_interrupted_resume_and_single_test(self):
        self.check_run("consensus")

    def test_repair_molab_interrupted_resume_and_single_test(self):
        self.check_run("repair")

    def test_disc_molab_interrupted_resume_and_single_test(self):
        self.check_run("disc")

    def test_token_disc_reuses_labels_on_resume_and_tests_once(self):
        self.check_run("token-disc")

    def test_relation_resume_and_control(self):
        self.check_run("relations")

    def check_run(self, mode):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "flickr30k" / (mode+"-01")
            self.enterContext(patch.multiple(molab, RUNS=root, DATA=root, HOME=root, LOCAL=True))
            self.enterContext(patch.object(assets, "LOCAL", True))
            self.enterContext(patch.object(molab, "prepare"))
            self.enterContext(patch.object(molab, "revision", return_value="offline"))
            self.enterContext(patch.dict(molab.EPOCHS, flickr30k=2))
            self.enterContext(patch.object(molab.flickr_val, "check_predictions"))
            self.enterContext(patch.object(sys, "argv", ["molab.py", "auto", "flickr30k", run.name, "--"+mode]))
            (root / "inference_result").mkdir()
            (root / "inference_result/FLICKR-indomain_generated_captions.json").write_text("[]")
            calls = []
            mined = []

            def simulate(script, flags, log=None):
                if script == "evidence_mining.py":
                    self.assertIn(mode, ("disc","token-disc","relations"))
                    mined.append(True)
                    path = run / "triples.npz"
                    path.write_bytes(b"offline")
                    molab.write_json(run/"triples.json",dict(sha256=molab.digest(path), counts={}))
                    return
                if script == "token_mining.py":
                    self.assertIn(mode,("token-disc","relations"))
                    mined.append(True)
                    path = run/"token_labels.npz"
                    path.write_bytes(b"offline token supervision")
                    molab.write_json(run/"token_labels.json",dict(sha256=molab.digest(path), counts={}))
                    return
                if script == "relation_index.py":
                    self.assertEqual(mode,"relations")
                    path = run/"relations.npz"
                    path.write_bytes(b"offline links")
                    molab.write_json(run/"relations.json",dict(sha256=molab.digest(path),labels=13))
                    mined.append(True)
                    return
                if script == "relation_audit.py":
                    self.assertEqual(mode,"relations")
                    self.assertTrue(Path(flags[1]).is_file() and Path(flags[3]).is_file())
                    molab.write_json(run/"relation-audit.json",dict(on={},off={}))
                    (run/"relation-audit.csv").touch()
                    return
                self.assertEqual(script, "consensus_run.py")
                split = flags[flags.index("--split")+1]
                self.assertEqual("--repair" in flags, mode == "repair")
                self.assertEqual("--disc" in flags, mode == "disc")
                self.assertEqual("--token-disc" in flags, mode == "token-disc")
                self.assertEqual("--relations" in flags, mode == "relations")
                self.assertEqual("--released_base" in flags, mode != "consensus" and split == "test")
                off = "--no_evidence" in flags
                calls.append((split, off))
                if split == "train":
                    self.assertEqual(flags[flags.index("--bs")+1], "256" if mode == "consensus" else "384")
                    self.assertEqual(flags[flags.index("--warmup_steps")+1],
                                     {"consensus":"1041","repair":"694","disc":"69","token-disc":"69","relations":"69"}[mode])
                    if "--smoke" in flags:
                        return
                    e = 1 + int("--resume_state" in flags)
                    if e == 2:
                        self.assertEqual(flags[flags.index("--resume_state")+1], str(run / "epoch-001.pt"))
                    pt = run / f"epoch-{e:03d}.pt"
                    torch.save({"model": {"epoch": torch.tensor(e)}}, pt)
                    pt.with_suffix(".json").write_text("{}")
                    molab.sync_epoch(pt)
                    if e == 1:
                        raise RuntimeError("interrupted")
                    return
                self.assertEqual(flags[flags.index("--bs")+1], "64")
                if split == "test" or off:
                    chosen = Path(flags[flags.index("--checkpoint")+1])
                    self.assertEqual(chosen, run / "best.pt")
                    self.assertEqual(torch.load(chosen, weights_only=True)["epoch"].item(), 1)
                out = Path(flags[flags.index("--out_dir")+1])
                molab.write_json(out / "flickr30k_generated_captions.json",
                                 [dict(prediction="a toy", consensus="a retrieved toy", gate=.1,
                                       local_attention=[.2], query_cosine=.98,
                                       token_counts=[3,1,2],mixed_retrievals=1,
                                       validation_mentions=[[2,3],[0,0],[1,2]],
                                       attention_bias=[0.]*5,disc_probs=[[.1,.1,.8]]*7)])

            def score(cmd, **kwargs):
                if cmd[-1] == "--full":
                    return molab.write_json(Path(cmd[-2]), {"images": 1000,
                        "scores_x100": dict.fromkeys(molab.benchmarks.METRICS, 51)})
                target = Path(cmd[-1])
                value = 62 if target.parent.name == "epoch-001" else 51
                if target.name == "consensus-metrics-fast.json":
                    self.assertEqual(json.loads(Path(cmd[-2]).read_bytes())[0]["prediction"], "a retrieved toy")
                    value = 55
                molab.write_json(target, {"scores_x100": {"CIDEr": value}})

            self.enterContext(patch.object(molab, "execute", side_effect=simulate))
            self.enterContext(patch.object(molab.subprocess, "run", side_effect=score))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                molab.main()
            molab.main()
            molab.main()
            self.assertEqual(calls[-2:], [("val", True), ("test", False)])
            self.assertEqual(calls.count(("test", False)), 1)
            result = json.loads((run / "comparison.json").read_bytes())
            self.assertEqual(result["best_epoch"], 1)
            if mode=="relations":
                self.assertEqual(len(mined),3)
                self.assertEqual(result["validation_relations"]["delta_cider"],11)
                self.assertEqual(result["validation_relations"]["audit"],dict(on={},off={}))
                self.assertEqual(result["test"]["1"]["delta_vs_token_01"]["CIDEr"],-11.8928)
            elif mode in ("disc","token-disc"):
                self.assertEqual(result["validation_discriminator"]["delta_cider"],11)
                self.assertEqual(len(mined),2 if mode=="token-disc" else 1)
                if mode=="token-disc":
                    history = json.loads((run/"best.json").read_bytes())["history"]
                    refs = history[0]["token_discriminator"]["reference_mentions"]
                    self.assertEqual(refs["support"]["rate"],.66667)
                    self.assertIsNone(refs["conflict"]["rate"])
                self.assertIn("delta_vs_repair_02", result["test"]["1"])
            elif mode == "repair":
                self.assertEqual(result["validation_repair"]["delta_cider"], 11)
                self.assertNotIn("validation_local_attention", result)
                config = json.loads((run / "config.json").read_bytes())
                self.assertEqual(config["repair"]["stages"], 1)
                self.assertNotIn("--base", config["flags"])
            else:
                self.assertEqual(result["validation_local_attention"]["delta_cider"], 11)
                self.assertEqual(result["validation_local_attention"]["delta_vs_retrieval_cider"], 7)
            self.assertEqual(len(result["test"]["1"]["scores_x100"]), 8)
            self.assertEqual(result["test"]["1"]["delta_vs_consensus"]["CIDEr"], -14.1037)
            self.assertTrue((run/"eval/epoch-001/flickr30k/benchmark.json").exists())
            self.assertEqual(sorted(p.name for p in run.glob("*.pt")), ["best.pt", "epoch-002.pt"])
            self.assertTrue((run / "COMPLETE.json").is_file())
