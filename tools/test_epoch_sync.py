"""Offline synchronization tests. No Drive, CUDA or torch dependency."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import molab

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from epoch_sync import EpochSync


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.run = self.home / "runs" / "flickr30k" / "test"
        self.run.mkdir(parents=True)
        self.enterContext(patch.multiple(molab, RUNS=self.home/"runs", DATA=self.home, LOCAL=True))
        self.enterContext(patch.object(molab, "revision", return_value="local"))
        self.enterContext(patch.object(molab.flickr_val, "check_predictions"))
        self.enterContext(patch.object(molab, "rc", side_effect=AssertionError("Network call")))
        (self.run/"train.log").write_text("first\n")
        molab.write_json(self.run/"config.json", {"retention": molab.RETENTION})
        self.path = self.run / "epoch-001.pt"
        self.path.write_bytes(b"state")
        self.path.with_suffix(".json").write_text("{}")

    def test_slow_upload_releases_gpu_before_scoring_and_preserves_log_snapshot(self):
        uploading, scored, released = threading.Event(), threading.Event(), threading.Event()
        actions = []

        def upload(run, *names):
            self.assertNotIn("train.log", names)
            if self.path.name in names:
                uploading.set()
                self.assertTrue(scored.wait(5), "Drive must not block GPU or CPU validation")
            actions.extend(names)

        def snapshot(directory, remote, names):
            self.assertEqual(names, ["train.log"])
            self.assertEqual(remote, molab.remote_dir(self.run))
            self.assertNotEqual(directory, self.run)
            with (self.run/"train.log").open("a") as stream:
                stream.write("another epoch\n")
            self.assertEqual((directory/"train.log").read_text(), "first\n")
            actions.append("snapshot")

        def generate(script, flags):
            self.assertTrue(uploading.wait(5))
            self.assertFalse(released.is_set())
            self.assertFalse(self.path.with_suffix(".ok").exists())
            actions.append("inference")

        def score(cmd, **kwargs):
            self.assertTrue(released.is_set())
            molab.write_json(Path(cmd[-1]), {"scores_x100": {"CIDEr": 63}})
            scored.set()

        def export(run, path):
            self.assertIn("snapshot", actions)
            self.assertIn("epoch-001.ok", actions)
            (run/"best.pt").write_bytes(b"model")
            return molab.digest(run/"best.pt")

        with patch.object(molab, "push", side_effect=upload), \
                patch.object(molab, "publish", side_effect=snapshot), \
                patch.object(molab, "execute", side_effect=generate), \
                patch.object(molab.subprocess, "run", side_effect=score), \
                patch.object(molab, "export_best", side_effect=export):
            molab.sync_epoch(self.path, signal_ready=released.set)
        self.assertEqual(actions[0], "inference")
        self.assertEqual(actions[-1], "best.json")
        self.assertFalse(list(self.run.glob(".log-*")))
        self.assertEqual(molab.restore(self.run, molab.listing(self.run)), self.path)
        self.assertEqual(json.loads((self.run/"best.json").read_bytes())["epoch"], 1)

    def test_failed_upload_never_publishes_winner_or_retires_checkpoint(self):
        released = threading.Event()
        original = self.run/"best.json"
        molab.write_json(original, {"history":[]})
        old = original.read_bytes()

        def fail(*args):
            self.assertTrue(released.wait(5))
            raise RuntimeError("rclone check failed")

        def score(cmd, **kwargs):
            molab.write_json(Path(cmd[-1]), {"scores_x100": {"CIDEr": 62}})

        with patch.object(molab, "push", side_effect=fail), patch.object(molab, "execute"), \
                patch.object(molab.subprocess, "run", side_effect=score), \
                patch.object(molab, "prune_checkpoints") as prune, \
                self.assertRaisesRegex(RuntimeError, "rclone check failed"):
            molab.sync_epoch(self.path, signal_ready=released.set)
        prune.assert_not_called()
        self.assertEqual(original.read_bytes(), old)
        self.assertFalse(self.path.with_suffix(".ok").exists())
        self.assertTrue(self.path.exists())

    def test_validation_failure_leaves_verified_full_state_for_recovery(self):
        signal = self.enterContext(patch.object(molab, "prune_checkpoints"))
        with patch.object(molab, "push"), patch.object(molab, "publish"), \
                patch.object(molab, "execute", side_effect=RuntimeError("failed generation")), \
                self.assertRaisesRegex(RuntimeError,"failed generation"):
            molab.sync_epoch(self.path, signal_ready=signal)
        signal.assert_not_called()
        self.assertFalse((self.run/"best.json").exists())
        self.assertEqual(molab.restore(self.run, molab.listing(self.run)), self.path)

    @unittest.skipUnless(os.name=="posix", "Molab uses POSIX pipes")
    def test_background_process_protocol_drains_last_and_bounds_queue(self):
        # Make the real uploader wait for proof that the second training epoch has
        # started. A blocking trainer or a second concurrent uploader fails the test.
        worker = self.home/"worker.py"
        worker.write_text("""
from pathlib import Path
import time
import molab
upload = molab.upload_checkpoint
def slow(path, **kwargs):
    if path.stem == 'epoch-001':
        for _ in range(500):
            if (path.parent/'next').exists():
                break
            time.sleep(.01)
        else:
            raise RuntimeError('training blocked on upload')
    elif not (path.parent/'epoch-001.ok').exists():
        raise RuntimeError('unordered checkpoint workers')
    upload(path,**kwargs)
molab.upload_checkpoint = slow
molab.main()
""")
        trainer = self.home/"trainer.py"
        trainer.write_text("""
import os
from pathlib import Path
from epoch_sync import backup
root=Path(os.environ['IFCAP_HOME'])
run=root/'runs/coco/trial'
assert os.environ['IFCAP_ASYNC_EPOCHS']=='2'
for epoch in (1,2):
    path=run/f'epoch-{epoch:03d}.pt'
    path.write_bytes(bytes([epoch]))
    path.with_suffix('.json').write_text('{}')
    backup.submit(root/'worker.py',path,final=epoch==2)
    if epoch==1:
        assert not path.with_suffix('.ok').exists()
        (run/'next').touch()
    else:
        assert path.with_suffix('.ok').exists()
        assert not (run/'epoch-001.pt').exists()
        assert backup.pending is None
""")
        run = self.home/"runs/coco/trial"
        run.mkdir(parents=True)
        molab.write_json(run/"config.json", {"retention":molab.RETENTION})
        env = dict(IFCAP_LOCAL_ONLY="1",IFCAP_HOME=str(self.home),
                   PYTHONPATH=os.pathsep.join([str(SRC),str(SRC.parent/"tools")]))
        with patch.dict(os.environ, env), (run/"train.log").open("w") as stream:
            molab.execute(str(trainer),["--epochs","2"],stream)
        self.assertEqual(molab.restore(run,molab.listing(run)).read_bytes(), b"\x02")

    @unittest.skipUnless(os.name=="posix", "Molab uses POSIX pipes")
    def test_worker_failure_before_or_after_release_is_fatal(self):
        for ready in (False, True):
            worker = self.home/"fail.py"
            worker.write_text("import os,sys\n" + ("os.write(int(sys.argv[3]),b'1')\n" if ready else "")
                              + "raise SystemExit(7)\n")
            queue = EpochSync()
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                queue.submit(worker,self.path,final=False)
                queue.submit(worker,self.path,final=True)
            self.assertEqual(caught.exception.returncode,7)
            self.assertIsNone(queue.pending)


if __name__ == "__main__":
    unittest.main()
