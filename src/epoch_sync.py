"""One checkpoint worker per boundary, with at most one upload in flight."""
import os
import subprocess
import sys


class EpochSync:
    def __init__(self):
        self.pending = None

    def drain(self):
        if self.pending is None:
            return
        worker, path = self.pending
        if worker.poll() is None:
            print(f"[Drive] Waiting for {path.name} before reusing the backup slot.", flush=True)
        code = worker.wait()
        self.pending = None
        if code:
            raise subprocess.CalledProcessError(code, worker.args)

    def submit(self, launcher, path, *, final):
        # Never advance best.json or prune past a failed or unfinished epoch.
        self.drain()
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as reader:
            try:
                cmd = [sys.executable, "-u", str(launcher), "sync-epoch", str(path), str(write_fd)]
                worker = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, pass_fds=(write_fd,))
                self.pending = worker, path
            finally:
                os.close(write_fd)
            # Only the worker may signal. EOF without the byte is a failure.
            if reader.read(1) != b"1":
                self.drain()
                raise RuntimeError(f"Missing validation signal for {path.name}")
        if final:
            print("[Drive] Draining final checkpoint and metrics before evaluation.", flush=True)
            self.drain()
        elif worker.poll() is not None:
            self.drain()
        else:
            print(f"[Train] GPU free after {path.stem}. Continuing while the worker finishes.", flush=True)


backup = EpochSync()
