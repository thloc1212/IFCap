"""Offline continuation tests with tiny checkpoints and the production launcher."""
from argparse import Namespace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import assets
import molab
from consensus_run import resume_cosine
from training_state import save_epoch


class ContinuationTests(unittest.TestCase):
    def test_restart_once_preserves_adam_and_rng(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = torch.nn.Sequential(*(torch.nn.Linear(1, 1) for _ in range(3)))
        opt = torch.optim.AdamW([dict(params=m.parameters()) for m in model], lr=2e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        old = get_linear_schedule_with_warmup(opt, 0, 1)
        args = Namespace(epochs=30, cosine_from_epoch=20, repair=True, warmup_steps=0,
                         lr=5e-6, branch_lr=2.5e-5, resume_state=root/"epoch-020.pt")
        self.enterContext(patch("training_state.subprocess.run"))

        def step(schedule):
            opt.zero_grad()
            model(torch.ones(1, 1)).sum().backward()
            opt.step()
            schedule.step()

        step(old)
        self.assertEqual(old.get_last_lr(), [0., 0., 0.])
        save_epoch(root, 20, 1., model, opt, old, scaler)
        draw = torch.rand(1)
        before = model[-1].bias.detach().clone()
        start, schedule = resume_cosine(args, model, opt, scaler, 2)
        self.assertEqual(start, 20)
        torch.testing.assert_close(torch.rand(1), draw)
        self.assertEqual(schedule.get_last_lr(), [5e-6, 5e-6, 2.5e-5])
        step(schedule)
        self.assertFalse(torch.equal(model[-1].bias, before))
        self.assertEqual(opt.state[model[-1].bias]["step"].item(), 2)
        for _ in range(9):
            step(schedule)
        save_epoch(root, 25, 1., model, opt, schedule, scaler)
        self.assertAlmostEqual(schedule.get_last_lr()[0], 2.5e-6, places=12)
        for _ in range(10):
            step(schedule)
        expected = [p.detach().clone() for p in model.parameters()]
        args.resume_state = root/"epoch-025.pt"
        with self.assertRaisesRegex(ValueError, "schedule progress"):
            resume_cosine(args, model, opt, scaler, 3)
        start, schedule = resume_cosine(args, model, opt, scaler, 2)
        self.assertEqual((start, schedule.last_epoch), (25, 10))
        for _ in range(10):
            step(schedule)
        self.assertEqual(schedule.get_last_lr(), [0., 0., 0.])
        for p, target in zip(model.parameters(), expected):
            self.assertTrue(torch.equal(p, target))

    def test_reject_wrong_source_or_mode(self):
        for name, mode in [("repair-02", "--extend-repair"), (molab.REPAIR_EXTENSION, "--repair")]:
            with patch.object(sys, "argv", ["molab.py", "auto", "flickr30k", name, mode]):
                with self.assertRaises(SystemExit) as err:
                    molab.main()
                self.assertEqual(err.exception.code, 2)

    def test_parent_stays_best(self):
        self.simulate_run(20)

    def test_better_epoch_wins(self):
        self.simulate_run(23)

    def simulate_run(self, winner):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        run = root/"flickr30k"/molab.REPAIR_EXTENSION
        parent = run.with_name("repair-02")
        parent.mkdir(parents=True)
        self.enterContext(patch.multiple(molab, RUNS=root, DATA=root, HOME=root, LOCAL=True))
        self.enterContext(patch.object(assets, "LOCAL", True))
        self.enterContext(patch.object(molab, "prepare"))
        self.enterContext(patch.object(molab, "revision", return_value="offline"))
        self.enterContext(patch.object(molab.flickr_val, "check_predictions"))
        self.enterContext(patch.object(sys, "argv", ["molab.py", "auto", "flickr30k",
                                                   run.name, "--extend-repair"]))
        pt = parent/"epoch-020.pt"
        torch.save({"model": {"epoch": 20}}, pt)
        pt.with_suffix(".ok").write_text(molab.digest(pt))
        history = [dict(epoch=i, val_cider=56.65 if i == 20 else 50, scores_x100={})
                   for i in range(1, 21)]
        molab.write_json(parent/"best.json", molab.select_best(history))
        self.enterContext(patch.dict(molab.REPAIR_PARENT, sha256=molab.digest(pt),
                                     history_sha256=molab.digest(parent/"best.json")))
        original = {p.name: p.read_bytes() for p in parent.iterdir()}
        starts, tests = [], []

        def simulate(script, flags, log=None):
            self.assertEqual(script, "consensus_run.py")
            self.assertIn("--repair", flags)
            split = flags[flags.index("--split")+1]
            if split == "train":
                for key, value in {"--bs": "384", "--epochs": "30", "--cosine_from_epoch": "20",
                                   "--warmup_steps": "0", "--lr": "5e-6", "--branch_lr": "2.5e-5"}.items():
                    self.assertEqual(flags[flags.index(key)+1], value)
                checkpoint = Path(flags[flags.index("--resume_state")+1])
                starts.append(checkpoint)
                if "--smoke" in flags:
                    return
                for epoch in range(int(checkpoint.stem[-3:])+1, 31):
                    file = run/f"epoch-{epoch:03d}.pt"
                    torch.save({"model": {"epoch": epoch}}, file)
                    file.with_suffix(".json").write_text("{}")
                    molab.sync_epoch(file)
                    if epoch == 24:
                        raise InterruptedError()
                return
            if split == "test":
                self.assertIn("--released_base", flags)
                weights = torch.load(flags[flags.index("--checkpoint")+1], weights_only=True)
                tests.append(weights["epoch"])
            out = Path(flags[flags.index("--out_dir")+1])
            molab.write_json(out/"flickr30k_generated_captions.json",
                             [dict(prediction="a toy", gate=.1, query_cosine=.98)])

        def score(cmd, **kwargs):
            if cmd[-1] == "--full":
                return molab.write_json(Path(cmd[-2]), dict(images=1000,
                    scores_x100=dict.fromkeys(molab.benchmarks.METRICS, 65.)))
            target = Path(cmd[-1])
            value = 57 if target.parent.name == f"epoch-{winner:03d}" else 56.65
            molab.write_json(target, {"scores_x100": {"CIDEr": value}})

        self.enterContext(patch.object(molab, "execute", side_effect=simulate))
        self.enterContext(patch.object(molab.subprocess, "run", side_effect=score))
        with patch.dict(molab.REPAIR_PARENT, sha256="0"*64), self.assertRaisesRegex(SystemExit, "marker"):
            run.mkdir()
            molab.seed_repair_extension(run)
        self.assertFalse((run/"best.pt").exists())
        with self.assertRaises(InterruptedError):
            molab.main()
        self.assertFalse(tests)
        molab.main()
        molab.main()
        self.assertEqual(starts, [pt, pt, run/"epoch-024.pt", run/"epoch-024.pt"])
        self.assertEqual(tests, [winner])
        self.assertEqual(original, {p.name: p.read_bytes() for p in parent.iterdir()})
        best = molab.read_best(run)
        self.assertEqual(best["epoch"], winner)
        self.assertEqual([r["epoch"] for r in best["history"]], list(range(1, 31)))
        self.assertEqual(sorted(p.name for p in run.glob("*.pt")), ["best.pt", "epoch-030.pt"])
        report = json.loads((run/"comparison.json").read_bytes())
        self.assertEqual(report["validation_gain_vs_repair_02"], .35 if winner == 23 else 0.)
        self.assertEqual(report["test"][str(winner)]["delta_vs_repair_02"]["CIDEr"], .1053)
        self.assertEqual(json.loads((run/"COMPLETE.json").read_bytes())["epoch"], 30)


if __name__ == "__main__":
    unittest.main()
