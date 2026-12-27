"""Offline binding path tests. No remote storage or GPU required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import molab
import assets
from binding import Memory, BindingMapper, parse
from binding_run import swap_pairs
from ClipCap import MappingNetwork


class BindingTests(unittest.TestCase):
    def test_parsing_and_leave_one_out(self):
        _, pairs = parse("A man is holding a red ball", {"man", "ball"})
        self.assertEqual(pairs, {("man", "holding"), ("holding", "ball"), ("red", "ball")})
        torch.manual_seed(31)
        rows = [(["ball"], f"red ball {i}", torch.randn(12)) for i in range(1025)]
        rows[0] = (["dog"], "blue dog", torch.randn(12))
        rows.append((["dog"], " Blue   DOG ", rows[0][2]))
        bank = Memory(rows, "cpu", min_df=1)
        self.assertEqual(len(bank.texts), 1025)
        ix = torch.tensor([0])
        q = bank.norm[ix]
        self.assertFalse((bank.retrieve(q, ix) == 0).any())
        memory, hard, ids = bank.lookup(q, ix)
        rt, ends, f, pad = memory
        self.assertEqual(hard, [["ball"]])
        self.assertEqual(bank.pairs[ids[0,0]], ("red", "ball"))
        self.assertEqual(pad.tolist(), [[False, True]])
        self.assertEqual(rt.shape, (1,5,12))
        self.assertEqual(ends.shape, (1,2,2))
        self.assertTrue(torch.isfinite(f).all())
        torch.testing.assert_close(f[0,0,12:15], torch.tensor([8.,65.,257.]).log())
        self.assertAlmostEqual(f[0,0,15].item(), 100., places=3)

    def test_swap_preserves_marginals_and_padding(self):
        words = ["red","blue","shirt","ball","playing","guitar"]
        ends = torch.tensor([[[0,2],[1,3],[4,5],[0,3]]])
        features = torch.arange(72).reshape(1,4,18).float()
        mask = torch.tensor([[False,False,False,True]])
        before = (torch.randn(1,5,12), ends, features, mask)
        after = swap_pairs(before, words)
        self.assertEqual(after[1].tolist(), [[[0,3],[1,2],[4,5],[0,3]]])
        self.assertEqual(ends[0,0,1].item(), 2)
        torch.testing.assert_close(after[2][0,0,6:12], features[0,1,6:12])
        torch.testing.assert_close(after[2][:,:,12:], features[:,:,12:])
        torch.testing.assert_close(after[3], mask)

    def test_mapper_zero_evidence_and_gradients(self):
        torch.manual_seed(21)
        base = MappingNetwork(2, 12, 3, 16, num_layers=1, num_heads=2)
        mapper = BindingMapper(base, torch.randn(6,16), heads=2)
        q, rt = torch.randn(2,12), torch.randn(2,5,12)
        ends = torch.randint(6,(2,4,2))
        stats = torch.randn(2,4,18)
        pad = torch.tensor([[False,False,True,True],[True]*4])
        for amp in (False,True):
            mapper.zero_grad()
            with torch.autocast("cpu", enabled=amp, dtype=torch.bfloat16):
                out = mapper(q, (rt,ends,stats,pad))
                torch.testing.assert_close(out[1], base(q, rt)[1])
                out.square().mean().backward()
            for layer in (mapper.left[1],mapper.right[1],mapper.stats[0],mapper.base.rt_linear):
                self.assertGreater(layer.weight.grad.norm().item(), 0)

    def test_run_best_test_and_swap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.enterContext(patch.multiple(molab, RUNS=root, DATA=root, HOME=root, LOCAL=True))
            self.enterContext(patch.object(assets,"LOCAL",True))
            self.enterContext(patch.object(molab, "prepare"))
            self.enterContext(patch.object(molab, "revision", return_value="offline"))
            self.enterContext(patch.dict(molab.EPOCHS, flickr30k=2))
            self.enterContext(patch.object(molab.flickr_val, "check_predictions"))
            self.enterContext(patch.object(sys,"argv",["molab.py","auto","flickr30k","binding-01","--binding"]))
            run = root/"flickr30k/binding-01"
            (root/"inference_result").mkdir()
            (root/"inference_result/FLICKR-indomain_generated_captions.json").write_text("[]")
            calls = []
            def simulate(script, flags, log=None):
                self.assertEqual(script,"binding_run.py")
                split = flags[flags.index("--split")+1]
                calls.append((split, "--swap" in flags))
                if split == "train":
                    self.assertNotIn("--base",flags)
                    self.assertEqual(flags[flags.index("--bs")+1],"256")
                    if "--smoke" in flags:
                        return
                    if "--resume_state" not in flags:
                        e = 1
                    else:
                        self.assertEqual(flags[flags.index("--resume_state")+1],str(run/"epoch-001.pt"))
                        e = 2
                    pt = run/f"epoch-{e:03d}.pt"
                    torch.save({"model":{"e":torch.tensor(e)}},pt)
                    pt.with_suffix(".json").write_text("{}")
                    molab.sync_epoch(pt)
                    if e == 1:
                        raise RuntimeError("interrupt")
                else:
                    path = Path(flags[flags.index("--out_dir")+1])
                    if split == "test" or "--swap" in flags:
                        self.assertEqual(flags[flags.index("--checkpoint")+1],str(run/"best.pt"))
                        self.assertFalse((run/"epoch-001.pt").exists())
                    swapped = "--swap" in flags
                    molab.write_json(path/"flickr30k_generated_captions.json",
                                     [dict(image_name="a", prediction="x" if swapped else "y",
                                           swapped_edges=2 if swapped else 0)])
            def score(cmd, **kwargs):
                if cmd[-1] == "--full":
                    return molab.write_json(Path(cmd[-2]), {"images": 1000,
                        "scores_x100": dict.fromkeys(molab.benchmarks.METRICS, 50)})
                dst = Path(cmd[-1])
                val = 60 if dst.parent.name=="epoch-001" else 50
                molab.write_json(dst, {"scores_x100":{"CIDEr":val}})
            self.enterContext(patch.object(molab,"execute",side_effect=simulate))
            self.enterContext(patch.object(molab.subprocess,"run",side_effect=score))
            with self.assertRaisesRegex(RuntimeError,"interrupt"):
                molab.main()
            molab.main()
            molab.main()
            self.assertEqual(calls[-2:],[("test",False),("val",True)])
            self.assertEqual(calls.count(("test",False)),1)
            result=json.loads((run/"comparison.json").read_bytes())
            self.assertEqual(result["best_epoch"],1)
            self.assertEqual(result["binding_swap_validation"]["clean_minus_swap_cider"],10)
            self.assertEqual(result["binding_swap_validation"]["changed_on_swapped"],1)
            self.assertTrue((run/"COMPLETE.json").exists())
