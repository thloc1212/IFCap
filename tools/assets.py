"""Versioned image-captioning assets, shared by all experiments."""
import binascii
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("IFCAP_HOME", "/marimo/ifcap")).resolve()
CACHE = Path(os.environ.get("IFCAP_ARCHIVES", HOME / "data/images/v1.0")).resolve()
MODELS = Path(os.environ.get("IFCAP_MODELS", CACHE / "models")).resolve()
DATA = HOME / "images-v1.0"
REMOTE = "kltnbackup:KLTNRUNS/ifcap"
LOCAL = os.environ.get("IFCAP_LOCAL_ONLY") == "1"
MANIFEST = ROOT / "tools/assets.json"
HASHES = json.loads(MANIFEST.read_bytes())
GPT_REV = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rc(*args):
    return subprocess.check_output(["rclone", *args], text=True)


def publish(directory, remote, names, immutable=False):
    if LOCAL:
        return
    filters = [opt for name in names for opt in ("--include", "/" + name)]
    rc("copy", str(directory), remote, "--checksum", *filters, *(["--immutable"] if immutable else []))
    rc("check", str(directory), remote, "--one-way", *filters)


def source(name):
    if name.endswith(".zip"):
        return "https://github.com/boreng0817/IFCap/releases/download/v1.0/" + name
    if name.startswith("models/gpt2/"):
        return f"https://huggingface.co/openai-community/gpt2/resolve/{GPT_REV}/{Path(name).name}"
    return f"https://openaipublic.azureedge.net/clip/models/{HASHES[name]}/ViT-B-32.pt"


def unpack(archive):
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            name = Path(item.filename)
            if (name.is_absolute() or ".." in name.parts or name.parts[0] != archive.stem):
                raise ValueError(f"Unsafe archive member: {item.filename}")
            if item.is_dir() or "__pycache__" in name.parts or name.suffix == ".pyc":
                continue
            if name.parts[0] == "annotations" and name.parts[1] in {"msrvtt", "msvd"}:
                continue
            if "cache" in name.parts or "tmp" in name.parts:
                continue
            dest = DATA / name
            if not dest.resolve().is_relative_to(DATA.resolve()):
                raise ValueError("Unexpected path outside data directory")
            if dest.is_file() and dest.stat().st_size == item.file_size:
                crc = 0
                with dest.open("rb") as f:
                    for block in iter(lambda: f.read(4 << 20), b""):
                        crc = binascii.crc32(block, crc)
                if crc == item.CRC:
                    continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            with z.open(item) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, 4 << 20)
            os.replace(tmp, dest)


def prepare(*, consensus_test=False):
    # This evaluation reads precomputed features and a run-specific best.pt.
    required = {k: v for k, v in HASHES.items() if not consensus_test or
                k in ("annotations.zip", "evaluation.zip") or k.startswith("models/gpt2/")}
    remote = REMOTE + "/data/images/v1.0"
    available = set()
    if not LOCAL:
        if MODELS != CACHE / "models":
            raise SystemExit("Use IFCAP_MODELS only in local mode")
        rc("mkdir", remote)
        available = set(rc("lsf", remote, "-R", "--files-only").splitlines())
    for name, expected in required.items():
        path = MODELS / name[7:] if name.startswith("models/") else CACHE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or digest(path) != expected:
            tmp = path.with_name(path.name + ".part")
            print(f"Fetching {name}", flush=True)
            if name in available:
                rc("copyto", remote + "/" + name, str(tmp), "--ignore-times")
            else:
                subprocess.run(["curl", "-fsSL", "--retry", "3", source(name), "-o", str(tmp)], check=True)
            if digest(tmp) != expected:
                raise SystemExit(f"SHA-256 mismatch for {name}. Stopping before extraction.")
            os.replace(tmp, path)
        print(f"SHA-256 OK  {name}", flush=True)
    if consensus_test:
        for name in ("annotations.zip", "evaluation.zip"):
            unpack(CACHE / name)
        print("Flickr30k features, GPT-2 and scorers ready:", DATA)
        return
    missing = [n for n in HASHES if n not in available]
    if not LOCAL and (missing or "_READY.json" not in available):
        if missing:
            publish(CACHE, remote, missing, immutable=True)
        filters = [opt for n in HASHES for opt in ("--include", "/" + n)]
        rc("check", str(CACHE), remote, "--one-way", *filters)
        shutil.copyfile(MANIFEST, CACHE / "_READY.json")
        publish(CACHE, remote, ["_READY.json"])
    for name in HASHES:
        if name.endswith(".zip"):
            unpack(CACHE / name)
    print("Image features, retrieval files, checkpoints and scorers ready:", DATA)
