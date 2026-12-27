"""Detach one Molab job per dataset/run ID. Only tail runs in the foreground."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def acquire(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def follow(command, log, *, tail_only=False):
    if not shutil.which("tail"):
        raise SystemExit("GNU tail is required for live logs.")
    if tail_only and not log.is_file():
        raise SystemExit(f"No session log yet: {log}")
    log.parent.mkdir(parents=True, exist_ok=True)
    process = None
    print("Live log:", log, flush=True)
    lock_path = log.with_suffix(".lock")
    with lock_path.open("a") as lock:
        if not tail_only and acquire(lock):
            with log.open("ab") as output:
                output.write(time.strftime("\n--- IFCap %Y-%m-%d %H:%M:%S UTC ---\n", time.gmtime()).encode())
                output.flush()
                process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(lock.fileno(),),
                )
            print(f"Background job started (PID {process.pid}).", flush=True)
        elif not tail_only:
            print("Job already running. Reattaching to its log.", flush=True)

    # The worker holds the lock after the launcher closes its descriptor.
    # Ctrl+C goes to the viewer's process group, never the detached job.
    print("tail -n 50 -F | Ctrl+C stops only this viewer.", flush=True)
    args = ["tail", "-n", "50", "-F", "-s", "0.2"]
    if process:
        args.append(f"--pid={process.pid}")
    viewer = subprocess.Popen([*args, str(log)])
    try:
        with lock_path.open("a") as probe:
            while viewer.poll() is None:
                if process is not None:
                    # Reap the child so GNU tail sees its PID disappear and drains the file.
                    process.poll()
                elif acquire(probe):
                    fcntl.flock(probe, fcntl.LOCK_UN)
                    # Another terminal started this worker. Its PID may no longer be
                    # available, so wait for the last tail poll after its lock releases.
                    time.sleep(0.5)
                    return 0
                time.sleep(0.2)
        if process is not None and process.poll() is not None:
            return process.returncode
        return viewer.returncode
    finally:
        if viewer.poll() is None:
            viewer.terminate()
            viewer.wait()


def check_previous(home):
    """Do not overlap a detached three-stage worker in this Linux session."""
    old = "cpul-joint-01"
    lock = home / "logs" / "flickr30k" / (old + ".lock")
    if lock.exists():
        with lock.open("r") as handle:
            if not acquire(handle):
                raise SystemExit(f"{old} still holds its lock. New job not started.")
    # A worker's child might outlive the process holding the lock.
    run = str(home / "runs" / "flickr30k" / old).encode()
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if any(a == run or a.startswith(run + b"/") for a in args):
            raise SystemExit(f"{old} still has a process (PID {path.parent.name}). New job not started.")
    print(f"{old}: no active worker detected in this session.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("flickr30k", "coco"))
    parser.add_argument("run_id")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--released-test", action="store_true", help="Evaluate consensus-01 with IFCap retrieval")
    mode.add_argument("--consensus", action="store_true", help="Train with local F_IDF attention")
    mode.add_argument("--repair", action="store_true", help="Recover query from masked retrieval evidence")
    mode.add_argument("--extend-repair", action="store_true", help="Continue repair-02 through epoch 30")
    mode.add_argument("--disc", action="store_true", help="Train the evidence discriminator")
    mode.add_argument("--relations", action="store_true", help="Directed relation reader")
    mode.add_argument("--token-disc", action="store_true", help="Classify individual retrieval tokens")
    mode.add_argument("--semantic", action="store_true", help="Train shared semantic adapter")
    mode.add_argument("--binding", action="store_true", help="Train semantic binding memory")
    mode.add_argument("--srr", action="store_true", help="Selective retrieval reliance")
    mode.add_argument("--cpul", action="store_true", help="Train the frozen IFCap utility selector")
    mode.add_argument("--joint", action="store_true", help="Fine-tune IFCap and CPUL jointly")
    parser.add_argument("--tail-only", action="store_true", help="Show logs without starting any job")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
        parser.error("Invalid run ID")
    log = Path(os.environ["IFCAP_HOME"]) / "logs" / args.dataset / (args.run_id + ".log")
    command = ["bash", str(Path(__file__).with_name("molab.sh")), "auto", args.dataset, args.run_id]
    if args.released_test:
        command.append("--released-test")
    if args.consensus:
        command.append("--consensus")
    if args.repair:
        command.append("--repair")
    if args.extend_repair:
        command.append("--extend-repair")
    if args.disc:
        command.append("--disc")
    if args.relations:
        command.append("--relations")
    if args.token_disc:
        command.append("--token-disc")
    if args.semantic:
        command.append("--semantic")
    if args.binding:
        command.append("--binding")
    if args.cpul:
        command.append("--cpul")
    if args.srr:
        command.append("--srr")
    if args.joint:
        if not args.tail_only:
            check_previous(Path(os.environ["IFCAP_HOME"]))
        command.append("--joint")
    try:
        return follow(command, log, tail_only=args.tail_only)
    except KeyboardInterrupt:
        print("\nViewer stopped. Run the same command to reattach or resume.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
