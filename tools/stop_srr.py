"""Stop only the named, detached Flickr30k SRR job in this local Molab session."""
import argparse
import os
from pathlib import Path
import re
import signal
import time

from launch import acquire


def processes():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().rstrip(b"\0").split(b"\0")
            if args[0]:
                yield int(path.parent.name), args
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def stop(home, name, timeout=30):
    if not re.fullmatch(r"srr-1stage-[0-9]+", name):
        raise SystemExit("Expected an explicit single-stage SRR run ID.")
    run = os.fsencode(home / "runs" / "flickr30k" / name)
    lock = home / "logs" / "flickr30k" / (name + ".lock")
    tail = [b"auto", b"flickr30k", name.encode(), b"--srr"]
    groups = set()
    for pid, args in processes():
        if len(args) != 6 or args[2:] != tail:
            continue
        try:
            cwd = Path(f"/proc/{pid}/cwd").resolve(strict=True)
            if cwd.parent != home or not cwd.name.startswith("src-"):
                continue
            if args[1] not in (b"tools/molab.py", os.fsencode(cwd / "tools/molab.sh")):
                continue
            if os.getsid(pid) == pid == os.getpgid(pid):
                os.killpg(pid, signal.SIGTERM)
                groups.add(pid)
                print(f"Sent SIGTERM to {name} (group {pid})", flush=True)
        except (FileNotFoundError, ProcessLookupError):
            continue

    deadline = time.monotonic() + timeout
    while True:
        busy = False
        if lock.is_file():
            with lock.open("r") as handle:
                busy = not acquire(handle)
        for pid, args in processes():
            try:
                if (groups and os.getpgid(pid) in groups) or any(
                        a == run or a.startswith(run + b"/") for a in args):
                    busy = True
                    break
            except ProcessLookupError:
                continue
        if not busy:
            print(f"{name}: no active worker or training process detected.")
            return
        if time.monotonic() >= deadline:
            raise SystemExit(f"{name} is still active. Refusing to start another run.")
        time.sleep(.25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    stop(Path(os.environ.get("IFCAP_HOME", "/marimo/ifcap")).resolve(), args.run_id)
