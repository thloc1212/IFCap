"""Offline tests for final scoring and the frozen Flickr30k comparison."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import benchmarks
import molab


class BenchmarkTests(unittest.TestCase):
    def test_frozen_references_and_missing_metrics(self):
        refs = benchmarks.references()["methods"]
        ours = refs["eval-consensus-01"]["scores_x100"]
        comparison = benchmarks.compare(ours)["methods"]
        self.assertEqual(comparison["IFCap paper"]["delta_x100"], {
            "BLEU-4": .5471, "METEOR": -.1822, "CIDEr": .7037, "SPICE": -.2181})
        self.assertEqual(comparison["IFCap-author"]["delta_x100"]["CIDEr"], .5799)
        self.assertEqual(comparison["repro-02"]["delta_x100"]["CIDEr"], 2.1037)
        self.assertNotIn("delta_x100", comparison["Adjudicated Captioning"])
        self.assertNotIn("delta_x100", comparison["PCM-Net + SynC L/14"])
        self.assertNotIn("delta_x100", comparison["TIPCap S4"])
        self.assertNotIn("delta_x100", refs["IFCap paper"])

    def test_incomplete_scores_do_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(molab, "push") as push, \
                patch.object(molab.subprocess, "run"):
            out = Path(tmp)
            for n, scores in [(1000, dict.fromkeys(benchmarks.FAST, 0.)),
                              (1014, dict.fromkeys(benchmarks.METRICS, 1.))]:
                molab.write_json(out/"metrics.json", dict(images=n, scores_x100=scores))
                with self.assertRaises(ValueError):
                    molab.score_test("flickr30k", out/"test.json", out, backup=True)
            push.assert_not_called()
            self.assertFalse((out/"benchmark.csv").exists())

    def test_cli_full_by_default_and_no_flickr_comparison_on_coco(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(molab, "push") as push:
            base = Path(tmp)
            self.enterContext(patch.multiple(molab, HOME=base, DATA=base))
            self.enterContext(patch.object(molab.flickr_val, "check_predictions"))
            def fake_score(cmd, **kwargs):
                self.assertEqual(cmd[-1], "--full")
                self.assertTrue(kwargs["check"])
                out = Path(cmd[-2])
                n = 1000 if out.parent.name == "flickr30k" else 5000
                molab.write_json(out, dict(images=n, scores_x100=dict.fromkeys(benchmarks.METRICS, 65.)))
            self.enterContext(patch.object(molab.subprocess, "run", side_effect=fake_score))
            (base/"inference_result").mkdir()
            for ds in ("coco", "flickr30k"):
                (base/"inference_result"/(molab.RELEASE[ds][1]+"_generated_captions.json")).touch()
                with patch.object(molab.sys, "argv", ["molab.py", "score", ds]):
                    molab.main()
                out = base/"scores"/ds
                self.assertEqual((out/"benchmark.csv").exists(), ds=="flickr30k")
                self.assertEqual(len(json.loads((out/"metrics.json").read_bytes())["scores_x100"]), 8)
                self.assertEqual(len(json.loads((out/"metrics-fast.json").read_bytes())["scores_x100"]), 6)
            with (out/"benchmark.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = {r["Method"]:r for r in csv.DictReader(f)}
            self.assertEqual(rows["IFCap paper"]["Delta BLEU-1"], "")
            self.assertEqual(rows["IFCap paper"]["Delta CIDEr"], "+0.6000")
            self.assertEqual(rows["PCM-Net + SynC L/14"]["Delta CIDEr"], "")
            push.assert_not_called()


if __name__ == "__main__":
    unittest.main()
