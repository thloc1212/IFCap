"""Molab only. Restore a single rclone remote without sourcing a shell file."""
import base64
import configparser
import io
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path


def restore(source, target):
    if not source.is_file():
        raise SystemExit("Upload KLTN_DRIVE_PRIVATE.env to /marimo first.")
    try:
        match = re.search(r"(?m)^\s*(?:export\s+)?RCLONE_CONFIG_B64\s*=\s*['\"]?([A-Za-z0-9+/=]+)['\"]?\s*$",
                          source.read_text(encoding="utf-8-sig"))
        cfg = configparser.RawConfigParser()
        cfg.read_string(base64.b64decode(match[1], validate=True).decode("utf-8-sig"))
        if not cfg.has_option("kltnbackup", "type"):
            raise ValueError
    except Exception:
        raise SystemExit("Invalid RCLONE_CONFIG_B64 or missing kltnbackup remote.") from None
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    remote = configparser.RawConfigParser()
    remote["kltnbackup"] = dict(cfg.items("kltnbackup"))
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as f:
        remote.write(f)
    os.chmod(f.name, 0o600)
    os.replace(f.name, target)


def ensure_rclone(home):
    if shutil.which("rclone"):
        return
    name = "rclone-v1.70.3-linux-amd64"
    payload = subprocess.check_output(["curl", "-fsSL", "--retry", "2",
                                       f"https://downloads.rclone.org/v1.70.3/{name}.zip"])
    if sha256(payload).hexdigest() != "7d69057e69385f6514a9684c7eaa424d972096b130284bb34dd967c4ed4f9dad":
        raise SystemExit("rclone download failed checksum validation")
    exe = home / "bin" / "rclone"
    exe.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        exe.write_bytes(z.read(name + "/rclone"))
    exe.chmod(0o700)


if __name__ == "__main__":
    restore(Path("/marimo/KLTN_DRIVE_PRIVATE.env"), Path(os.environ["RCLONE_CONFIG"]))
    ensure_rclone(Path(os.environ["IFCAP_HOME"]))
    subprocess.run(["rclone", "lsf", "kltnbackup:", "--max-depth", "1", "--dirs-only"],
                   stdout=subprocess.DEVNULL, check=True)
    print("Drive OK")
