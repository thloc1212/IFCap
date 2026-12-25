"""Start one Molab job per dataset/run ID and follow it from this terminal."""
import argparse
from collections import deque
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def acquire(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def follow(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    process = None
    print("Live log:", log, flush=True)
    with log.with_suffix(".lock").open("a") as lock, log.open("a+b") as output:
        if acquire(lock):
            print("Starting job. Ctrl+C stops only the log viewer.", flush=True)
            offset = output.seek(0, os.SEEK_END)
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True,
                                       pass_fds=(lock.fileno(),))
        else:
            print("Job already running. Following its log.", flush=True)
    # Only the worker holds the lock now, even if the viewer closes.
    with log.open("rb") as reader, log.with_suffix(".lock").open("a") as probe:
        if process:
            reader.seek(offset)
        else:
            sys.stdout.buffer.writelines(deque(reader, maxlen=50))
            sys.stdout.buffer.flush()
        while True:
            done = process.poll() is not None if process else acquire(probe)
            while block := reader.read(65536):
                sys.stdout.buffer.write(block)
                sys.stdout.buffer.flush()
            if done:
                return process.returncode if process else 0
            time.sleep(0.4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("flickr30k", "coco"))
    parser.add_argument("run_id")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
        parser.error("Invalid run ID")
    log = Path(os.environ["IFCAP_HOME"]) / "logs" / args.dataset / (args.run_id + ".log")
    command = ["bash", str(Path(__file__).with_name("molab.sh")), "auto", args.dataset, args.run_id]
    try:
        return follow(command, log)
    except KeyboardInterrupt:
        print("\nViewer stopped. Run the same command to reattach or resume.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
