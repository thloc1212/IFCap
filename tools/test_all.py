"""Exercise unattended startup and live logs without a GPU or Drive."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import assets
import molab


class AllTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.run_dir = self.base / "runs/flickr30k/repro-01"
        self.enterContext(patch.multiple(molab, DATA=self.base, RUNS=self.base / "runs", LOCAL=True))
        self.enterContext(patch.object(assets, "LOCAL", True))
        self.enterContext(patch.object(molab.flickr_val, "DATA", self.base))
        self.enterContext(patch.object(assets, "rc", side_effect=AssertionError("Unexpected rclone call")))
        for folder in ("retrieved_sentences", "retrieved_entity"):
            directory = self.base / "annotations" / folder
            directory.mkdir(parents=True)
            (directory / molab.flickr_val.NAME).touch()

    def auto(self):
        with patch.object(sys, "argv", ["molab.py", "auto", "flickr30k", "repro-01"]), \
                patch.dict(os.environ), patch.object(molab, "revision", return_value="test"):
            molab.main()

    def test_released_evaluation_restarts_only_scoring(self):
        run = self.run_dir.with_name("eval-consensus-01")
        src = run.with_name("consensus-01")
        src.mkdir(parents=True)
        weights = src / "best.pt"
        weights.write_bytes(b"fixture")
        sha = assets.digest(weights)
        molab.write_json(src / "best.json", {"epoch": 19, "sha256": sha})
        cli = ["molab.py", "auto", "flickr30k", run.name]
        self.enterContext(patch.object(molab, "CONSENSUS_BEST", sha))
        self.enterContext(patch.object(molab, "train", side_effect=AssertionError("No training")))
        self.enterContext(patch.object(molab, "prepare"))
        self.enterContext(patch.object(molab, "revision", return_value="eval-revision"))
        self.enterContext(patch.object(molab.metadata, "version", return_value="fixture"))
        self.enterContext(patch.object(molab.flickr_val, "check_predictions"))
        self.enterContext(patch.dict(os.environ))

        def simulate(script, flags, log):
            self.assertEqual(script, "consensus_run.py")
            self.assertIn("--released_base", flags)
            self.assertEqual(flags[flags.index("--split")+1], "test")
            self.assertEqual(Path(flags[flags.index("--checkpoint")+1]), weights)
            self.assertEqual(Path(flags[flags.index("--out_dir")+1]), run)
            molab.write_json(run / "flickr30k_generated_captions.json", [])

        worker = self.enterContext(patch.object(molab, "execute", side_effect=simulate))
        with patch.object(sys, "argv", cli), self.assertRaises(SystemExit):
            molab.main()
        self.enterContext(patch.object(sys, "argv", cli + ["--released-test"]))
        with patch.object(molab.subprocess, "run", side_effect=RuntimeError("scoring interrupted")):
            with self.assertRaisesRegex(RuntimeError, "scoring interrupted"):
                molab.main()
        self.assertFalse((run / "COMPLETE.json").exists())
        def full_score(cmd, **kw):
            self.assertEqual(cmd[-1], "--full")
            molab.write_json(Path(cmd[-2]), {"images": 1000, "scores_x100": dict.fromkeys(molab.benchmarks.METRICS, 60)})
        with patch.object(molab.subprocess, "run", side_effect=full_score) as score:
            molab.main()
            molab.main()
            score.assert_called_once()
        worker.assert_called_once()
        report = json.loads((run / "comparison.json").read_bytes())
        self.assertEqual(report["delta_cider"]["consensus_01_online"], 3.3061)
        self.assertEqual(len(report["scores_x100"]), 8)
        self.assertTrue((run / "benchmark.csv").is_file())
        self.assertFalse(list(run.glob("*.pt")))
        self.assertEqual(weights.read_bytes(), b"fixture")

    def test_srr_single_stage(self):
        self.run_dir = self.run_dir.with_name("srr-1stage-01")
        calls = []
        def worker(script, flags, log):
            self.assertEqual(script, "reliance_train.py")
            self.assertNotIn("--base", flags)
            self.assertEqual(flags[flags.index("--epochs")+1], "20")
            self.assertEqual(flags[flags.index("--bs")+1], "256")
            if "--smoke" in flags:
                return
            calls.append(flags)
            if len(calls) == 1:
                self.assertNotIn("--resume_state", flags)
                self.checkpoint(1)
                raise RuntimeError("interrupted")
            self.assertEqual(flags[flags.index("--resume_state")+1], str(self.run_dir/"epoch-001.pt"))
            self.checkpoint(20)

        with patch.object(molab, "setup_data"), patch.object(molab, "revision", return_value="test"), \
                patch.object(molab, "execute", side_effect=worker), patch.object(molab, "validate_flickr"), \
                patch.object(molab, "compare_flickr") as compare:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                molab.train("flickr30k", self.run_dir, None, srr=True)
            for _ in range(2):
                molab.train("flickr30k", self.run_dir, None, srr=True)
            self.assertEqual(len(calls), 2)
            compare.assert_called_once_with(self.run_dir)

    def test_interruption_and_resume(self):
        calls = []

        def simulate(script, args, log):
            calls.append(args)
            if "--smoke" in args:
                return
            if "--resume_state" not in args:
                self.checkpoint(1)
                raise RuntimeError("session interrupted")
            self.checkpoint(20)

        with patch.object(molab, "setup_data") as setup, \
                patch.object(molab, "execute", side_effect=simulate), \
                patch.object(molab, "validate_flickr") as validate, \
                patch.object(molab, "compare_flickr") as compare:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.auto()
            self.assertFalse((self.run_dir / "COMPLETE.json").exists())
            # A partial newer file must never be loaded.
            (self.run_dir / "epoch-002.pt").write_bytes(b"partial")
            self.auto()
            self.auto()
            self.assertEqual(len(calls), 4)
            self.assertEqual(["--smoke" in args for args in calls], [True, False, True, False])
            self.assertIn(str(self.run_dir / "epoch-001.pt"), calls[3])
            self.assertEqual(setup.call_count, 2)
            validate.assert_called_once_with(self.run_dir, self.run_dir / "epoch-001.pt")
            compare.assert_called_once_with(self.run_dir)
            self.assertTrue((self.run_dir / "COMPLETE.json").exists())

    def checkpoint(self, epoch):
        path = self.run_dir / f"epoch-{epoch:03d}.pt"
        path.write_bytes(b"test fixture")
        path.with_suffix(".ok").write_text(molab.digest(path))
        path.with_suffix(".json").write_text("{}")

    def test_rotation_checks_exact_run_and_hashes(self):
        import json
        run = self.run_dir
        run.mkdir(parents=True)
        self.checkpoint(1)
        self.checkpoint(2)
        latest = run / "epoch-002.pt"
        best = run / "best.pt"
        best.write_bytes(b"best")
        (run / "labels-001.pt").write_bytes(b"label cache")
        (run / "epoch-003.pt").write_bytes(b"incomplete")
        molab.write_json(run / "best.json", {"epoch": 1, "history": [1, 2], "sha256": molab.digest(best)})
        rows = [{"Name": p.name, "Hashes": {"sha256": molab.digest(p)}} for p in run.iterdir()]
        deleted = []
        def remote(cmd, path, *args):
            if cmd == "lsjson":
                self.assertEqual(path, molab.remote_dir(run))
                return json.dumps(rows)
            self.assertEqual(cmd, "deletefile")
            self.assertEqual(args, ("--drive-use-trash=false",))
            deleted.append(path)
        with patch.object(molab, "LOCAL", False), patch.object(molab, "rc", side_effect=remote):
            molab.write_json(run / "config.json", {})
            molab.prune_checkpoints(run, latest)
            molab.write_json(run / "config.json", {"retention": molab.RETENTION})
            for p in (latest, best):
                hashes = next(r["Hashes"] for r in rows if r["Name"] == p.name)
                hashes["sha256"] = "bad"
                with self.assertRaises(SystemExit):
                    molab.prune_checkpoints(run, latest)
                hashes["sha256"] = molab.digest(p)
            self.assertEqual(deleted, [])
            molab.prune_checkpoints(run, latest)
            self.assertEqual(deleted, [molab.remote_dir(run) + "/epoch-001.pt"])
            self.assertTrue(all(p.exists() for p in [latest, best, run / "labels-001.pt",
                                                     run / "epoch-001.json", run / "epoch-003.pt"]))

    def test_failed_setup_never_starts_training(self):
        with patch.object(molab, "setup_data", side_effect=RuntimeError("offline")), \
                patch.object(molab, "execute") as train:
            with self.assertRaisesRegex(RuntimeError, "offline"):
                self.auto()
            train.assert_not_called()

    def test_cpul_auto_restarts_from_verified_checkpoint(self):
        self.run_dir = self.run_dir.with_name("cpul-01")
        calls = []

        def worker(script, flags, output):
            self.assertEqual(script, "cpul_train.py")
            self.assertNotIn("--random_mask", flags)
            calls.append(flags)
            if "--smoke" in flags:
                return
            if "--resume_state" not in flags:
                self.checkpoint(1)
                raise RuntimeError("interrupted")
            self.checkpoint(20)

        with patch.object(sys, "argv", ["molab.py", "auto", "flickr30k", "cpul-01", "--cpul"]), \
                patch.object(molab, "revision", return_value="fake"), patch.dict(os.environ), \
                patch.object(molab, "frozen_base", return_value=self.base / "best.pt"), \
                patch.object(molab, "setup_data"), patch.object(molab, "execute", side_effect=worker), \
                patch.object(molab, "validate_flickr"), patch.object(molab, "compare_flickr") as compare:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                molab.main()
            molab.main()
            molab.main()
            self.assertTrue(molab.is_cpul(self.run_dir))
            self.assertEqual(len(calls), 4)
            self.assertIn(str(self.run_dir / "epoch-001.pt"), calls[-1])
            compare.assert_called_once_with(self.run_dir)

    def test_log_and_failure(self):
        log, terminal = io.StringIO(), io.StringIO()
        script = self.base / "fail.py"
        script.write_text("print('diagnostic')\nraise SystemExit(5)\n")
        with contextlib.redirect_stdout(terminal), self.assertRaises(subprocess.CalledProcessError) as exc:
            molab.execute(str(script), [], log)
        self.assertEqual(exc.exception.returncode, 5)
        self.assertEqual(log.getvalue(), "diagnostic\n")
        self.assertEqual(terminal.getvalue(), log.getvalue())

    def test_joint_auto_resume_and_done(self):
        self.run_dir = self.run_dir.with_name("cpul-2stage-01")
        calls = []

        def worker(script, flags, output):
            self.assertEqual(script, "joint_train.py")
            self.assertEqual(flags[flags.index("--epochs")+1], "10")
            self.assertEqual(flags[flags.index("--bs")+1], "256")
            self.assertNotIn("--teacher", flags)
            self.assertIn("--teacher_batch", flags)
            calls.append(flags)
            if "--smoke" in flags:
                return
            if "--resume_state" not in flags:
                self.checkpoint(1)
                raise RuntimeError("session interrupted")
            self.checkpoint(10)

        original = molab.fetch

        def local(run, name, *args):
            if name == "best.pt":
                return run / name
            return original(run, name, *args)

        with patch.object(sys, "argv", ["molab.py", "auto", "flickr30k", "cpul-2stage-01", "--joint"]), \
                patch.object(molab, "revision", return_value="fake"), patch.dict(os.environ), \
                patch.object(molab, "fetch", side_effect=local), \
                patch.object(molab, "setup_data"), patch.object(molab, "execute", side_effect=worker), \
                patch.object(molab, "validate_flickr"), patch.object(molab, "compare_flickr") as compare:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                molab.main()
            molab.main()
            molab.main()
            self.assertTrue(molab.is_joint(self.run_dir))
            self.assertFalse(molab.is_cpul(self.run_dir))
            self.assertEqual(len(calls), 4)
            self.assertIn(str(self.run_dir / "epoch-001.pt"), calls[-1])
            compare.assert_called_once_with(self.run_dir)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Molab uses Linux file locks")
    def test_joint_refuses_old_worker(self):
        from launch import acquire, check_previous
        lock = self.base / "logs/flickr30k/cpul-joint-01.lock"
        lock.parent.mkdir(parents=True)
        with lock.open("w") as handle:
            self.assertTrue(acquire(handle))
            with self.assertRaisesRegex(SystemExit, "still holds"):
                check_previous(self.base)
        check_previous(self.base)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Molab uses Linux process groups")
    def test_stop_srr_is_targeted_and_idempotent(self):
        from stop_srr import stop
        import signal
        import time
        src = self.base / "src-test"
        (src / "tools").mkdir(parents=True)
        (src / "tools/molab.py").write_text(
            'import subprocess, sys, pathlib\n'
            'p = subprocess.Popen(["sleep", "45"])\n'
            'pathlib.Path(sys.argv[3]).touch()\np.wait()\n')
        workers = []
        try:
            for name in ("srr-1stage-01", "srr-1stage-02"):
                workers.append(subprocess.Popen([sys.executable, "tools/molab.py", "auto", "flickr30k",
                                                 name, "--srr"], cwd=src, start_new_session=True))
                for _ in range(100):
                    if (src / name).exists():
                        break
                    time.sleep(.02)
                self.assertTrue((src / name).exists())
            for _ in range(2):
                stop(self.base, "srr-1stage-01", timeout=3)
            self.assertEqual(workers[0].wait(timeout=2), -signal.SIGTERM)
            self.assertIsNone(workers[1].poll())
        finally:
            for worker in workers:
                if worker.poll() is None:
                    os.killpg(worker.pid, signal.SIGTERM)
                worker.wait(timeout=3)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Molab uses Linux file locks")
    def test_viewer_can_reattach(self):
        self.check_reattach("eval-consensus-01", "--released-test")
        self.check_reattach("consensus-01", "--consensus")
        self.check_reattach("repair-02", "--repair")
        self.check_reattach("repair-02-ext10", "--extend-repair")
        self.check_reattach("disc-01", "--disc")
        self.check_reattach("token-01", "--token-disc")
        self.check_reattach("relations-01", "--relations")
        self.check_reattach("semantic-02", "--semantic")
        self.check_reattach("binding-01", "--binding")
        self.check_reattach("srr-01", "--srr")
        self.check_reattach("cpul-01", "--cpul")
        self.check_reattach("cpul-2stage-01", "--joint")

    def check_reattach(self, run_id, mode):
        import shutil
        import signal
        import time

        viewer = self.base / "launch.py"
        shutil.copyfile(Path(__file__).with_name("launch.py"), viewer)
        (self.base / "molab.sh").write_text(
            'echo "$@" >> "$IFCAP_HOME/invocations"\necho one\nsleep 2\necho done\n')
        command = [sys.executable, viewer, "flickr30k", run_id, mode]
        env = dict(os.environ, IFCAP_HOME=str(self.base))
        started = self.base / "invocations"
        started.unlink(missing_ok=True)
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True,
                              start_new_session=True) as first:
            for _ in range(100):
                if started.exists():
                    break
                time.sleep(0.02)
            self.assertTrue(started.exists())
            # A terminal sends SIGINT to the entire foreground process group.
            os.killpg(first.pid, signal.SIGINT)
            text, _ = first.communicate(timeout=4)
            self.assertIn("Background job started", text)
            self.assertIn("tail -n 50 -F", text)
        second = subprocess.check_output(command, env=env, text=True, timeout=6)
        self.assertIn("already running", second)
        self.assertIn("done", second)
        self.assertEqual(started.read_text(), f"auto flickr30k {run_id} {mode}\n")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Molab uses GNU tail")
    def test_tail_only_never_starts_worker(self):
        command = [sys.executable, Path(__file__).with_name("launch.py"),
                   "--tail-only", "flickr30k", "repro-02"]
        env = dict(os.environ, IFCAP_HOME=str(self.base))
        log = self.base / "logs/flickr30k/repro-02.log"
        missing = subprocess.run(command, env=env, capture_output=True, text=True, timeout=4)
        self.assertNotEqual(missing.returncode, 0)
        self.assertFalse(log.exists())
        log.parent.mkdir(parents=True)
        log.write_text("".join(f"line-{n:03d}\n" for n in range(65)))
        text = subprocess.check_output(command, env=env, text=True, timeout=4)
        self.assertNotIn("line-014", text)
        self.assertIn("line-015", text)
        self.assertIn("line-064", text)
        self.assertNotIn("Background job started", text)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Molab uses GNU tail")
    def test_tail_drains_worker_failure(self):
        import shutil

        viewer = self.base / "launch.py"
        shutil.copyfile(Path(__file__).with_name("launch.py"), viewer)
        (self.base / "molab.sh").write_text('echo "setup failed" >&2\nexit 17\n')
        result = subprocess.run([sys.executable, viewer, "flickr30k", "repro-02"],
                                env=dict(os.environ, IFCAP_HOME=str(self.base)),
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 17)
        self.assertIn("setup failed", result.stdout)


if __name__ == "__main__":
    unittest.main()
