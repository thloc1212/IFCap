"""Offline tests for checkpoint selection. No training, inference or network."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import molab


class FlickrTests(unittest.TestCase):
    def test_split_flags(self):
        flags = molab.training_flags("flickr30k")
        self.assertEqual(flags[flags.index("--epochs") + 1], "20")
        self.assertEqual(flags[flags.index("--bs") + 1], "256")
        self.assertEqual(flags[flags.index("--warmup_steps") + 1], "1041")
        coco = molab.training_flags("coco")
        self.assertEqual([coco[coco.index(key)+1] for key in ("--bs", "--epochs", "--warmup_steps")],
                         ["80", "5", "5000"])
        a = molab.validation_flags("flickr30k", "model", "out", validation=True)
        b = molab.validation_flags("flickr30k", "model", "out")
        self.assertIn("annotations/flickr30k/val_captions.json", a)
        self.assertIn(molab.flickr_val.NAME, a)
        self.assertIn("annotations/flickr30k/test_captions.json", b)
        self.assertIn("caption_flickr30k_image_flickr30k_7.json", b)
        self.assertNotIn(molab.flickr_val.NAME, b)

    def test_selection_resume_and_report(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(molab, "push") as push, \
                patch.object(molab, "execute") as execute, \
                patch.object(molab, "revision", return_value="fake-sha"), \
                patch.object(molab.flickr_val, "check_predictions") as check, \
                patch.object(molab.subprocess, "run") as scorer:
            run = Path(folder) / "flickr30k" / "rotation"
            run.mkdir(parents=True)
            self.enterContext(patch.multiple(molab, RUNS=Path(folder), LOCAL=True))
            molab.write_json(run / "config.json", {"retention": molab.RETENTION})
            for epoch in range(1, 21):
                checkpoint = run / f"epoch-{epoch:03d}.pt"
                torch.save({"model": {"value": torch.tensor(epoch)}}, checkpoint)
                checkpoint.with_suffix(".json").write_text("{}")
                value = 65 if epoch in (12, 19) else 60
                def score(cmd, **kwargs):
                    if cmd[-1] == "--full":
                        molab.write_json(Path(cmd[-2]), {"images": 1000, "scores_x100": dict.fromkeys(molab.benchmarks.METRICS, value)})
                    else:
                        molab.write_json(Path(cmd[-1]), {"scores_x100": {"CIDEr": value}})
                scorer.side_effect = score
                molab.sync_epoch(checkpoint)
                self.assertEqual(list(run.glob("epoch-*.pt")), [checkpoint])
                self.assertEqual(molab.restore(run, molab.listing(run)), checkpoint)
            self.assertEqual(len(check.call_args_list), 20)
            self.assertTrue(all("--full" not in call.args[0] for call in scorer.call_args_list))
            self.assertTrue(all(call.args[1] == "val" for call in check.call_args_list))
            self.assertEqual(torch.load(run / "best.pt", weights_only=True)["value"].item(), 12)
            best = json.loads((run / "best.json").read_bytes())
            self.assertEqual(best["epoch"], 12)
            self.assertEqual(best["checkpoint"], "best.pt")
            self.assertEqual(molab.best_weights(run, best), run / "best.pt")
            self.assertEqual(best["sha256"], molab.digest(run / "best.pt"))
            self.assertEqual(len(list(run.glob("epoch-*.json"))), 20)
            self.assertEqual(len(best["history"]), 20)
            self.assertEqual(sum(call.args[-1] == "best.pt" for call in push.call_args_list), 2)
            molab.validate_flickr(run, checkpoint)
            self.assertEqual(execute.call_count, 20)
            args = molab.argparse.Namespace(command="eval", dataset="flickr30k", run_id=run.name,
                                            epoch=None, full=True, debug=False)
            with patch.object(molab, "restore", side_effect=AssertionError("Best full state retired")):
                molab.evaluate(args, run)
            self.assertEqual(scorer.call_args.args[0][-1], "--full")
            self.assertIn("benchmark.csv", push.call_args.args)
            flags = execute.call_args.args[1]
            self.assertEqual(flags[flags.index("--weight_path") + 1], str(run / "best.pt"))
            with patch.object(molab, "evaluate", side_effect=[
                {"CIDEr": 64.1}, {"CIDEr": 62}
            ]) as evaluate:
                molab.compare_flickr(run)
                self.assertEqual([c.args[0].epoch for c in evaluate.call_args_list], [12, 20])
            report = json.loads((run / "comparison.json").read_bytes())
            self.assertEqual(report["test"]["12"]["delta_vs_author"]["CIDEr"], -0.4238)
            self.assertEqual(report["delta_vs_repro_02"]["CIDEr"], 1.1)
            self.assertEqual(report["best_epoch"], 12)

    def test_setup_only(self):
        with patch.object(molab, "prepare") as prepare, \
                patch.object(molab.flickr_val, "build") as build, \
                patch.object(molab, "train") as train, \
                patch.object(molab, "evaluate") as evaluate, \
                patch.dict(os.environ), \
                patch.object(molab.sys, "argv", ["molab.py", "setup", "flickr30k"]):
            molab.main()
            prepare.assert_called_once()
            build.assert_called_once()
            train.assert_not_called()
            evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
