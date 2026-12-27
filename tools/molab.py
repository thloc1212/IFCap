"""IFCap on a disposable GPU instance. Run via tools/molab.sh."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from assets import DATA, HOME, LOCAL, MODELS, REMOTE, ROOT, digest, prepare, publish, rc
import benchmarks
import flickr_val

EPOCHS = {"coco": 5, "flickr30k": 20}
BATCH_SIZE = {"coco": 80, "flickr30k": 256}
REPAIR_BATCH_SIZE = 384
REPAIR_EXTENSION = "repair-02-ext10"
REPAIR_PARENT = {
    "run": "repair-02", "epoch": 20, "extra_epochs": 10,
    "commit": "33334d2208bdfce1e9856d5b964dd2ae442194e3",
    "sha256": "d3033198ff9f2961b28f56e0129b3436d0fbd61c73e813fa586651d869e6a7ea",
    "history_sha256": "549cb04e2a8e45ceeed65f59299d54472632b1e394764bd2dc3afcf31badbcc7",
}


def flickr_warmup(batch_size):
    """Preserve the original warmup fraction using full batches only."""
    steps = (145000 // batch_size) * EPOCHS["flickr30k"]
    return round(5000 * steps / ((145000 // 80) * 30))


WARMUP = {"coco": 5000, "flickr30k": flickr_warmup(BATCH_SIZE["flickr30k"])}
REPAIR_WARMUP = flickr_warmup(REPAIR_BATCH_SIZE)
DEVICE = os.environ.get("IFCAP_DEVICE", "cuda:0")
RUNS = HOME / "runs"
CPUL_BASE = {"run": "repro-02", "epoch": 17,
             "sha256": "c795c5163c393325a3575f3c4e5f9d3530c2525888ec3c7a7bc5fb80d70a7931"}
JOINT_EPOCHS = 10
SRR_EPOCHS = EPOCHS["flickr30k"]
RETENTION = "best-and-latest-v1"
RELEASED_TEST = "eval-consensus-01"
CONSENSUS_BEST = "9219b39b7cb2df25a7d616595cf7f0d2907bcf84b67ed37db393880bbed32329"


def is_semantic(run):
    path = run / "config.json"
    return path.is_file() and "semantic" in json.loads(path.read_bytes())


def is_binding(run):
    path = run / "config.json"
    return path.is_file() and "binding" in json.loads(path.read_bytes())


def is_consensus(run):
    path = run / "config.json"
    return path.is_file() and "consensus" in json.loads(path.read_bytes())


def is_repair(run):
    path = run / "config.json"
    return path.is_file() and "repair" in json.loads(path.read_bytes())


def is_disc(run):
    path = run / "config.json"
    return path.is_file() and "discriminator" in json.loads(path.read_bytes())


def disc_flag(run):
    if run.name.startswith("relations-"):
        return "--relations"
    return "--token-disc" if run.name.startswith("token-") else "--disc"


def memory_flags(split="train", checkpoint=None, out=None, *, train_batch=BATCH_SIZE["flickr30k"],
                 epochs=None, lr="2e-5"):
    flags = ["--device", DEVICE, "--language_model", str(MODELS / "gpt2"), "--split", split]
    if split == "train":
        return flags + ["--bs", str(train_batch), "--epochs", str(epochs or EPOCHS["flickr30k"]),
                        "--lr", lr]
    return flags + ["--checkpoint", str(checkpoint), "--out_dir", str(out), "--bs", "64"]


def reliance_flags():
    return ["--device", DEVICE,
            "--language_model", str(MODELS / "gpt2"), "--bs", str(BATCH_SIZE["flickr30k"]),
            "--epochs", str(SRR_EPOCHS), "--gpt_lr", "2e-5", "--mapping_lr", "2e-5",
            "--pairs", "64", "--weight", "0.01"]


def is_srr(run):
    path = run / "config.json"
    return path.is_file() and "srr" in json.loads(path.read_bytes())


def joint_flags():
    return ["--device", DEVICE, "--base", str(frozen_base()), "--teacher_batch", "32",
            "--language_model", str(MODELS / "gpt2"), "--bs", str(BATCH_SIZE["flickr30k"]),
            "--epochs", str(JOINT_EPOCHS), "--gpt_lr", "2e-6", "--mapping_lr", "1e-5",
            "--utility_lr", "1e-4", "--aux_weight", "0.01"]


def is_joint(run):
    path = run / "config.json"
    return path.is_file() and "joint" in json.loads(path.read_bytes())


def frozen_base():
    return fetch(RUNS / "flickr30k" / CPUL_BASE["run"], "best.pt", CPUL_BASE["sha256"])


def cpul_flags():
    return ["--device", DEVICE, "--base", str(frozen_base()),
            "--language_model", str(MODELS / "gpt2"),
            "--rt_path", "annotations/flickr30k/flickr30k_train_seed30_var0.04.json",
            "--bs", str(BATCH_SIZE["flickr30k"]), "--epochs", str(EPOCHS["flickr30k"]),
            "--lr", "0.0003", "--label_batch", "64"]


def is_cpul(run):
    path = run / "config.json"
    return path.is_file() and "cpul" in json.loads(path.read_bytes())


def write_json(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def revision():
    return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()


def remote_dir(run):
    return REMOTE + "/runs/" + run.relative_to(RUNS).as_posix()


def listing(run):
    if LOCAL:
        return {p.name for p in run.glob("*") if p.is_file()}
    parent = remote_dir(run.parent)
    rc("mkdir", parent)
    if run.name + "/" not in rc("lsf", parent, "--dirs-only").splitlines():
        return set()
    return set(rc("lsf", remote_dir(run), "--files-only").splitlines())


def push(run, *names):
    publish(run, remote_dir(run), names)


def read_best(run):
    # Read-only status queries must never replace a training process's index.
    data = (run / "best.json").read_bytes() if LOCAL else rc("cat", remote_dir(run) + "/best.json")
    return json.loads(data)


def fetch(run, name, expected=None):
    path = run / name
    run.mkdir(parents=True, exist_ok=True)
    if not LOCAL and not (expected and path.exists() and digest(path) == expected):
        tmp = run / (name + ".download")
        rc("copyto", remote_dir(run) + "/" + name, str(tmp), "--ignore-times")
        if expected and digest(tmp) != expected:
            raise SystemExit("Failed SHA-256 verification: " + name)
        os.replace(tmp, path)
    if not path.is_file() or (expected and digest(path) != expected):
        raise SystemExit("Invalid or missing file: " + name)
    return path


def verified_epochs(names):
    return sorted(n[:9] for n in names if re.fullmatch(r"epoch-\d{3}\.ok", n)
                  and n[:9] + ".pt" in names and n[:9] + ".json" in names)


def restore(run, names, epoch=None):
    verified = verified_epochs(names)
    stem = f"epoch-{epoch:03d}" if epoch else (verified[-1] if verified else None)
    if stem not in verified:
        raise SystemExit("No matching verified epoch")
    checksum = fetch(run, stem + ".ok").read_text().strip()
    if not re.fullmatch("[a-f0-9]{64}", checksum):
        raise SystemExit("Bad checkpoint marker")
    return fetch(run, stem + ".pt", checksum)


def best_weights(run, best):
    # Older best.json files named the original full checkpoint even though
    # the inference export was already published separately as best.pt.
    return fetch(run, "best.pt", best.get("sha256"))


def export_best(run, checkpoint):
    """Export only inference weights, independently of rotating optimizer states."""
    import torch
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    tmp = run / "best.pt.part"
    torch.save(state["model"], tmp)
    os.replace(tmp, run / "best.pt")
    push(run, "best.pt")
    return digest(run / "best.pt")


def seed_repair_extension(run):
    """Read the pinned parent state. Write the inherited selection only to the child."""
    if run != RUNS / "flickr30k" / REPAIR_EXTENSION:
        raise SystemExit("Unexpected repair continuation destination")
    source = run.with_name(REPAIR_PARENT["run"])
    epoch = REPAIR_PARENT["epoch"]
    stem = f"epoch-{epoch:03d}"
    print(f"Verifying {source.name}/{stem}.pt and validation history", flush=True)
    if fetch(source, stem + ".ok").read_text().strip() != REPAIR_PARENT["sha256"]:
        raise SystemExit("Unexpected repair-02 checkpoint marker")
    index = fetch(source, "best.json", REPAIR_PARENT["history_sha256"])
    history = json.loads(index.read_bytes())["history"]
    best = select_best(history)
    if [r["epoch"] for r in history] != list(range(1, epoch + 1)) or best["epoch"] != epoch:
        raise SystemExit("Parent validation winner must match the continuation checkpoint")
    checkpoint = fetch(source, stem + ".pt", REPAIR_PARENT["sha256"])
    best["sha256"] = export_best(run, checkpoint)
    write_json(run / "best.json", best)
    push(run, "best.json")
    print(f"Inherited best epoch {epoch}, validation CIDEr {best['val_cider']:.4f}", flush=True)
    return checkpoint


def prune_checkpoints(run, latest):
    """Rotate only this run's verified full states. Keep metrics and hashes."""
    config = run / "config.json"
    if not config.is_file() or json.loads(config.read_bytes()).get("retention") != RETENTION:
        return
    if (run.parent.parent != RUNS or run.parent.name not in EPOCHS or latest.parent != run
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run.name)):
        raise ValueError("Invalid retention scope")
    if LOCAL:
        names = listing(run)
    else:
        rows = json.loads(rc("lsjson", remote_dir(run), "--files-only", "--hash", "--max-depth", "1"))
        files = {row["Name"]: row for row in rows}
        if len(files) != len(rows):
            raise SystemExit("Duplicate remote filenames. Checkpoints left intact.")
        names = set(files)
    verified = verified_epochs(names)
    if not verified or latest.name != verified[-1] + ".pt":
        raise SystemExit("Latest verified epoch mismatch. Checkpoints left intact.")
    if len(verified) == 1:
        return
    # publish() checks the upload before creating the marker. On resume,
    # restore() checks the same hash before validation or rotation.
    expected = {latest.name: latest.with_suffix(".ok").read_text().strip()}
    if run.parent.name == "flickr30k":
        best = json.loads((run / "best.json").read_bytes())
        if len(best["history"]) != int(latest.stem[-3:]) or "best.json" not in names:
            raise SystemExit("Validation incomplete. Checkpoints left intact.")
        expected["best.pt"] = best["sha256"]
    for name, checksum in expected.items():
        if name not in names or not re.fullmatch("[a-f0-9]{64}", checksum):
            raise SystemExit(f"Missing {name} or checksum. Checkpoints left intact.")
        actual = digest(run / name) if LOCAL else files[name].get("Hashes", {}).get("sha256")
        if not actual:
            # Some rclone builds only expose MD5 for Drive. Check the local
            # SHA-256 and compare against Drive using its available hash.
            fetch(run, name, checksum)
            rc("check", str(run), remote_dir(run), "--one-way", "--include", "/" + name)
        elif actual != checksum:
            raise SystemExit(f"Unverified {name}. Checkpoints left intact.")
    for stem in verified[:-1]:
        path = run / (stem + ".pt")
        if not LOCAL:
            rc("deletefile", remote_dir(run) + "/" + path.name, "--drive-use-trash=false")
        path.unlink(missing_ok=True)
        print("Retired full checkpoint:", path.name, flush=True)


def upload_checkpoint(path, *, background):
    run = path.parent
    marker = path.with_suffix(".ok")
    checksum = digest(path)
    # The trainer may already be appending the next epoch while rclone checks.
    names = [path.name, path.with_suffix(".json").name, "config.json", "versions.txt"]
    if not background:
        names.append("train.log")
    push(run, *names)
    marker.write_text(checksum + "\n", encoding="ascii")
    push(run, marker.name)
    print("Checkpoint verified:", path.name, flush=True)
    if background:
        with tempfile.TemporaryDirectory(dir=run, prefix=".log-") as tmp:
            shutil.copyfile(run / "train.log", Path(tmp) / "train.log")
            publish(Path(tmp), remote_dir(run), ["train.log"])


def sync_epoch(path, signal_ready=None):
    run = path.parent
    if (run.parent.parent != RUNS or run.parent.name not in EPOCHS
            or not re.fullmatch(r"epoch-\d{3}\.pt", path.name)):
        raise SystemExit("Invalid checkpoint path")
    started = time.monotonic()
    if signal_ready is None:
        upload_checkpoint(path, background=False)
        if run.parent.name == "flickr30k":
            validate_flickr(run, path)
    else:
        print(f"[Drive] Uploading {path.name} in the background.", flush=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            upload = pool.submit(upload_checkpoint, path, background=True)

            def release_gpu():
                if upload.done():
                    upload.result()  # Report known errors before releasing training.
                print(f"[Train] {path.stem} GPU work complete in {time.monotonic()-started:.1f}s after save.",
                      flush=True)
                signal_ready()

            if run.parent.name == "flickr30k":
                validate_flickr(run, path, release_gpu=release_gpu, checkpoint_uploaded=upload.result)
            else:
                release_gpu()
            upload.result()
    prune_checkpoints(run, path)
    print(f"[Drive] {path.stem} backup complete in {time.monotonic()-started:.1f}s.", flush=True)


def training_flags(ds):
    return [
        "--bs", str(BATCH_SIZE[ds]), "--epochs", str(EPOCHS[ds]),
        "--warmup_steps", str(WARMUP[ds]), "--device", DEVICE, "--lr", "0.00002",
        "--random_mask", "--prob_of_random_mask", "0.4", "--clip_model", "ViT-B/32",
        "--language_model", str(MODELS / "gpt2"), "--using_hard_prompt", "--soft_prompt_first",
        "--prefix", "coco" if ds == "coco" else "flickr", "--use_amp", "--num_workers", "4",
        "--k", "5", "--using_clip_features", "--random_seed", "30",
        "--path_of_datasets", f"annotations/{ds}/{ds}_texts_features_ViT-B32.pickle",
        "--rt_path", f"annotations/{ds}/{ds}_train_seed30_var0.04.json",
    ]


def execute(script, flags, log=None):
    cmd = [sys.executable, "-u", str(ROOT / "src" / script), *flags]
    if log is None:
        subprocess.run(cmd, cwd=DATA, stderr=subprocess.STDOUT, check=True)
        return
    # Mirror output to the terminal and to the checkpointed training log.
    env = os.environ.copy()
    env.pop("IFCAP_ASYNC_EPOCHS", None)
    if os.name == "posix" and "--epochs" in flags and "--smoke" not in flags:
        env["IFCAP_ASYNC_EPOCHS"] = flags[flags.index("--epochs")+1]
    with subprocess.Popen(cmd, cwd=DATA, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as child:
        for line in child.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, cmd)


def setup_data(ds):
    prepare()
    if ds == "flickr30k":
        flickr_val.build()


def ensure_fidf(run, names, output):
    """Publish the index last so a pre-training interruption can be retried."""
    if {"fidf.json", "fidf.npz"} <= names:
        report = json.loads(fetch(run, "fidf.json").read_bytes())
        fetch(run, "fidf.npz", report["sha256"])
        print("Reusing verified F_IDF bank:", report["directions"], "directions", flush=True)
        return
    if verified_epochs(names):
        raise SystemExit("Missing F_IDF bank for a trained checkpoint. Restore the original files.")
    print("Mining F_IDF contrasts from the Flickr30k train captions.", flush=True)
    execute("fidf.py", ["--out_dir", str(run)], output)
    push(run, "fidf.npz")
    push(run, "fidf.json")


def ensure_triples(run, names, output):
    if "triples.json" in names:
        meta = json.loads(fetch(run, "triples.json").read_bytes())
        fetch(run, "triples.npz", meta["sha256"])
        print("Restored verified discriminator triples", meta["counts"], flush=True)
        return
    if verified_epochs(names):
        raise SystemExit("Cannot replace the discriminator supervision of an existing checkpoint")
    source = run.with_name("disc-01")
    if disc_flag(run) in ("--token-disc", "--relations") and {"triples.json","triples.npz"} <= listing(source):
        # Only precomputed text candidates, never weights, scores or generated captions.
        sha = "51fcea8b222d97106493c44c09d53eaa51aaa437583a7de8c2367f0a6345f37c"
        meta = json.loads(fetch(source,"triples.json").read_bytes())
        if meta["sha256"] != sha:
            raise SystemExit("Unexpected source of training pairs in disc-01")
        (run/"triples.npz").write_bytes(fetch(source,"triples.npz",sha).read_bytes())
        write_json(run/"triples.json",meta)
        print("Reusing verified text candidates from disc-01", flush=True)
    else:
        execute("evidence_mining.py", ["--device", DEVICE, "--out_dir", str(run)], output)
    push(run, "triples.npz")
    push(run, "triples.json")


def ensure_tokens(run, names, output):
    if "token_labels.json" in names:
        meta = json.loads(fetch(run,"token_labels.json").read_bytes())
        fetch(run,"token_labels.npz",meta["sha256"])
        print("Restored verified token labels",meta["counts"],flush=True)
        return
    if verified_epochs(names):
        raise SystemExit("Cannot regenerate token supervision mid-training")
    print("Localizing single-token contradictions in train captions",flush=True)
    execute("token_mining.py",["--device",DEVICE,"--out_dir",str(run)],output)
    push(run,"token_labels.npz")
    push(run,"token_labels.json")


def ensure_relations(run, names, output=None):
    if "relations.json" in names:
        meta = json.loads(fetch(run,"relations.json").read_bytes())
        fetch(run,"relations.npz",meta["sha256"])
        print("Verified relation index",meta["labels"],flush=True)
        return
    if verified_epochs(names) or output is None:
        raise SystemExit("Missing relation index for an existing checkpoint")
    execute("relation_index.py",["--out_dir",str(run)],output)
    push(run,"relations.npz")
    push(run,"relations.json")


def train(ds, run, resume, cpul=False, joint=False, srr=False, binding=False, semantic=False,
          consensus=False, repair=False, disc=False):
    automatic = resume is None
    names = listing(run)
    print("Results:", run if LOCAL else remote_dir(run), flush=True)
    if "COMPLETE.json" in names:
        print("Already completed:", run.name)
        if "comparison.json" in names:
            print(fetch(run, "comparison.json").read_text(encoding="utf-8"))
        return
    if automatic:
        resume = "config.json" in names
        if names and not resume:
            raise SystemExit("Incomplete run metadata. Check the run directory before reusing this ID.")
        print("Resuming" if resume else "New run", run.name, flush=True)
        if binding or consensus or repair or disc:
            prepare()  # Lookup is online, no legacy top-7 JSON needed.
        else:
            setup_data(ds)
    epochs = JOINT_EPOCHS if joint else EPOCHS[ds]
    config = {"sha": revision(), "dataset": ds, "assets": "images/v1.0", "retention": RETENTION,
              "epoch_sync": "background-v1" if os.name == "posix" else "blocking"}
    extra = ["--out_dir", str(run)]
    extension = repair and run.name == REPAIR_EXTENSION
    if disc:
        script = "consensus_run.py"
        flags = memory_flags(train_batch=384) + [disc_flag(run), "--warmup_steps", str(flickr_warmup(384))]
        schedule = f"warmup={flickr_warmup(384)} steps, linear"
        config["discriminator"] = dict(stages=1, seed=30, gpt="pretrained", mapping="random",
            variance=.016, base_k=5, hard_k=7, train_mask=.4, branch_lr=1e-4,
            triplets_per_type=64, auxiliary=.1, training="grouped train texts + frozen NLI pseudo-labels",
            labels=["same_scene", "conflict", "unknown"], optimizer="AdamW", scheduler="linear")
        if disc_flag(run) in ("--token-disc", "--relations"):
            config["discriminator"].update(labels=["support","conflict","unknown"],unit="word occurrence",
                window=5, gain=.25, veto=.60, training="online group support + matched NLI repairs")
            if disc_flag(run)=="--relations":
                config["relations"] = dict(parser="en_core_web_sm-3.8.0",support=2,weight=.05,
                                           control="disable relation residual only",prior="CLIP text ridge")
                print("One stage. Relation reader, token filter, mapping and pretrained GPT-2.",flush=True)
            else:
                print("Single-stage token discriminator, IFCap mapping and GPT-2.", flush=True)
        else:
            print("Fresh training. Discriminator, IFCap mapping and GPT-2 in one stage.", flush=True)
    elif repair:
        if extension:
            epochs = REPAIR_PARENT["epoch"] + REPAIR_PARENT["extra_epochs"]
        flags = memory_flags(train_batch=REPAIR_BATCH_SIZE, epochs=epochs, lr="5e-6" if extension else "2e-5")
        flags += ["--repair", "--warmup_steps", "0" if extension else str(REPAIR_WARMUP)]
        script = "consensus_run.py"
        schedule = f"warmup={REPAIR_WARMUP} steps, linear"
        config["repair"] = dict(stages=1, seed=30, gpt="pretrained", mapping="random",
                                variance=.016, base_k=5, hard_k=7, hard_threshold=3,
                                train_mask=.4, neighbors=64, local_captions=12,
                                type_mask=.20, window_radius=2, width=128, heads=4,
                                branch_lr=1e-4, recovery_weight=.10, verification_weight=.05,
                                max_gain=.5, optimizer="AdamW", scheduler="linear",
                                loss="CE + clean centered CLIP cosine loss + IDF word BCE")
        if extension:
            flags += ["--cosine_from_epoch", str(REPAIR_PARENT["epoch"]), "--branch_lr", "2.5e-5"]
            config["continuation"] = REPAIR_PARENT
            config["repair"].update(gpt="restored", mapping="restored", branch_lr=2.5e-5,
                                    scheduler="cosine", optimizer_state="restored")
            schedule = "cosine decay over 10 extra epochs, no warmup"
            print(f"Continuing repair-02 through epoch {epochs} in {run.name}", flush=True)
        else:
            print("Single-stage repair: train from GPT-2, online validation, released base on test.",
                  flush=True)
    elif consensus:
        flags = memory_flags() + ["--warmup_steps", str(WARMUP[ds])]
        script = "consensus_run.py"
        schedule = f"warmup={WARMUP[ds]} steps, linear"
        config["consensus"] = dict(stages=1, seed=30, gpt="pretrained", mapping="random",
                                   variance=.016, base_k=5, hard_k=7, hard_threshold=3,
                                   train_mask=.4, neighbors=64, local_captions=8,
                                   window_radius=2, width=128, heads=4, branch_lr=1e-4,
                                   selection="F_IDF medoid", readout="train text ridge",
                                   loss="CE", optimizer="AdamW", scheduler="linear")
        print("Single-stage F_IDF local attention, original query, online train-only retrieval.", flush=True)
    elif binding:
        flags = memory_flags()
        schedule = "5% warmup + cosine"
        config["binding"] = {"stages": 1, "gpt": "pretrained", "mapping": "random", "loss": "CE",
                             "seed": 30, "scales": [7, 64, 256, 1024], "slots": 16, "min_df": 5,
                             "rank_exponent": -0.75, "noise_variance": .016}
        script = "binding_run.py"
        print("Single-stage binding memory: new mapping, CE, online retrieval from train texts.", flush=True)
    elif srr:
        epochs = SRR_EPOCHS
        flags = reliance_flags()
        schedule = "5% warmup + cosine"
        config["srr"] = {"stages": 1, "gpt": "pretrained", "mapping": "random",
                         "aux_gradient": "mapping_only", "epochs": epochs, "seed": 30}
        script = "reliance_train.py"
        print("Single-stage SRR: pretrained GPT-2 + new mapping, CE and SRR from epoch 1.", flush=True)
    elif joint:
        flags = joint_flags()
        schedule = "5% warmup + cosine"
        config["joint"] = {"base": CPUL_BASE, "utility_init": "random", "teacher": "frozen Stage 1 online", "epochs": epochs}
        script = "joint_train.py"
        print("Stage 2: repro-02 + freshly initialized utility predictor. Train GPT-2, mapping and utility together.", flush=True)
    elif cpul:
        flags = cpul_flags()
        schedule = "CPUL cosine LR"
        config["cpul"] = CPUL_BASE
        script = "cpul_train.py"
        print("CPUL: frozen repro-02 epoch 17, training the utility and interaction heads", flush=True)
    else:
        flags = training_flags(ds)
        schedule = f"warmup={WARMUP[ds]} steps"
        extra = ["--state_dir", str(run), "--out_dir", str(run)]
        script = "main.py"
        if semantic:
            os.environ["PYTHONHASHSEED"] = "30"  # stable hard-prompt set order on resume
            flags[flags.index("--num_workers")+1] = "0"
            flags += ["--semantic", "--noise_variance", "0.016", "--semantic_weight", "0.1",
                      "--semantic_margin", "0.04", "--adapter_lr", "0.0001"]
            config["semantic"] = {"stages": 1, "gpt": "pretrained", "mapping": "random",
                                  "directions": "train-only F_IDF contextual differences",
                                  "noise": "isotropic Gaussian", "variance": .016,
                                  "views": 2, "adapter": [512, 1024, 512],
                                  "objective": "CE + worst-view signed margin",
                                  "optimizer": "AdamW", "scheduler": "linear", "seed": 30}
            print("Single-stage semantic adapter. IFCap retrieval, unchanged Gaussian noise.", flush=True)
    config["flags"] = flags
    if repair or disc:
        config.update(selection="max validation CIDEr x100",
                      retrieval="B/32 train-only bank, IFCap released soft and hard base at test")
    elif binding or consensus:
        config.update(selection="max validation CIDEr x100", retrieval="online train-only")
    elif ds == "flickr30k":
        if not all((DATA / "annotations" / folder / flickr_val.NAME).is_file()
                   for folder in ("retrieved_sentences", "retrieved_entity")):
            raise SystemExit("Run bash tools/molab.sh setup flickr30k first.")
        config.update(selection="max validation CIDEr x100", retrieval=flickr_val.NAME)
    run.mkdir(parents=True, exist_ok=True)
    if resume:
        if "config.json" not in names:
            raise SystemExit("Unknown run. Use run to start a new ID.")
        previous = json.loads(fetch(run, "config.json").read_bytes())
        if previous != config:
            raise SystemExit(f"Use the original settings and checkout {previous['sha']}")
        fetch(run, "versions.txt")
        if "train.log" in names:
            fetch(run, "train.log")
        if ds == "flickr30k":
            if "best.json" in names:
                fetch(run, "best.json")
            else:
                write_json(run / "best.json", {"history": []})
        if verified_epochs(names):
            if disc and disc_flag(run)=="--relations":
                ensure_relations(run,names)
            checkpoint = restore(run, names)
            if ds == "flickr30k":
                # A session can stop between checkpoint verification and validation.
                validate_flickr(run, checkpoint)
            prune_checkpoints(run, checkpoint)
            extra += ["--resume_state", str(checkpoint)]
    else:
        if names or any(run.iterdir()):
            raise SystemExit("Run ID in use. Use resume or choose a new ID.")
        versions = sorted(f"{p.name}=={p.version}" for p in metadata.distributions() if p.name)
        (run / "versions.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")
        write_json(run / "config.json", config)
        push(run, "config.json", "versions.txt")
    if extension and not verified_epochs(names):
        extra += ["--resume_state", str(seed_repair_extension(run))]
    log = run / "train.log"
    print("Training log:", log, flush=True)
    last = f"epoch-{epochs:03d}"
    if last not in verified_epochs(names):
        print(f"Checking one batch on {DEVICE}: batch={flags[flags.index('--bs')+1]}, "
              f"epochs={epochs}, {schedule}", flush=True)
        with log.open("a", encoding="utf-8") as output:
            if semantic:
                ensure_fidf(run, names, output)
            if disc:
                ensure_triples(run, names, output)
                if disc_flag(run) in ("--token-disc", "--relations"):
                    ensure_tokens(run,names,output)
                if disc_flag(run)=="--relations" and not verified_epochs(names):
                    ensure_relations(run,names,output)
            smoke_args = extra if extension else ["--out_dir", str(run)]
            execute(script, [*flags, *smoke_args, "--smoke"], output)
            print("Smoke batch passed. Starting training.", flush=True)
            execute(script, flags + extra, output)
    if last not in verified_epochs(listing(run)):
        raise SystemExit("Final checkpoint has not been verified")
    if ds == "flickr30k":
        compare_flickr(run)
    elif automatic and ds == "coco":
        evaluate(argparse.Namespace(command="eval", dataset=ds, run_id=run.name,
                                    epoch=EPOCHS[ds], full=True, debug=False), run)
    push(run, "train.log")
    write_json(run / "COMPLETE.json", {"epoch": epochs, "sha": config["sha"]})
    push(run, "COMPLETE.json")
    print("Completed", run.name)


# Evaluation settings from the image scripts in the v1.0 README.
RELEASE = {
    "coco": ("train_coco/coco-indomain-004.pt", "COCO-indomain"),
    "flickr30k": ("train_flickr30k/flickr-indomain-0014.pt", "FLICKR-indomain"),
    "nocaps": ("train_coco/coco-indomain-005.pt", "overall"),
}


def validation_flags(ds, checkpoint, out, *, validation=False, cpul=False, threshold=None, joint=False):
    split = "nocaps_corpus" if ds == "nocaps" else "test_captions"
    retrieval = {"coco": "coco_image_coco_9", "flickr30k": "flickr30k_image_flickr30k_7",
                 "nocaps": "coco_image_nocaps_7"}[ds]
    retrieval_file = "caption_" + retrieval + ".json"
    if validation:
        if ds != "flickr30k":
            raise ValueError("Only Flickr30k has validation retrieval")
        split, retrieval_file = "val_captions", flickr_val.NAME
    flags = [
        "--device", DEVICE, "--clip_model", "ViT-B/32", "--language_model", str(MODELS / "gpt2"),
        "--name_of_datasets", ds, "--weight_path", str(checkpoint), "--out_path", str(out),
        "--path_of_val_datasets", f"annotations/{ds}/{split}.json", "--using_image_features",
        "--name_of_entities_text", "coco_entities" if ds == "coco" else "vinvl_vgoi_entities",
        "--threshold", {"coco": "0.4", "flickr30k": "0.3", "nocaps": "0.2"}[ds],
        "--retrieved_info", retrieval_file, "--k", "5",
        "--prompt_ensemble", "--using_hard_prompt", "--soft_prompt_first",
    ]
    if cpul:
        flags[flags.index("--weight_path") + 1] = str(frozen_base())
        flags += ["--cpul_head", str(checkpoint)]
        if not validation:
            if threshold is None:
                raise ValueError("Missing validation threshold")
            flags += ["--cpul_threshold", str(threshold)]
    elif ds != "nocaps":
        flags += ["--entity_filtering", "--K", "5" if ds == "coco" else "3"]
    if ds == "flickr30k":
        flags.append("--using_greedy_search")
    if joint:
        if ds != "flickr30k" or cpul:
            raise ValueError("Incompatible joint evaluation settings")
        flags.append("--joint")
    return flags


def select_best(history):
    """Keep the earliest epoch on a tie. Only validation enters this decision."""
    winner = max(history, key=lambda item: item["val_cider"])
    return {**winner, "checkpoint": "best.pt", "history": history}


def repetition_stats(predictions):
    repeated = single = 0
    for row in predictions:
        words = row["prediction"].split()
        counts = Counter(words)
        repeated += max(counts.values(), default=0) >= 5
        single += len(words) > 1 and len(counts) == 1
    return {"images": len(predictions), "repeat5": repeated, "single_word_loop": single}


def validate_flickr(run, checkpoint, *, release_gpu=None, checkpoint_uploaded=None):
    epoch = int(checkpoint.stem.split("-")[1])
    index = run / "best.json"
    previous = json.loads(index.read_bytes()) if index.exists() else {"history": []}
    history = previous["history"]
    if len(history) == epoch:
        if release_gpu:
            release_gpu()
        return
    if [row["epoch"] for row in history] != list(range(1, epoch)):
        raise SystemExit("Incomplete validation history. Check the run ID and Drive files.")
    out = run / "validation" / checkpoint.stem
    out.mkdir(parents=True, exist_ok=True)
    binding = is_binding(run)
    consensus = is_consensus(run)
    repair = is_repair(run)
    disc = is_disc(run)
    flags = memory_flags("val", checkpoint, out) if binding or consensus or repair or disc else validation_flags(
        "flickr30k", checkpoint, out, validation=True, cpul=is_cpul(run), joint=is_joint(run))
    if repair:
        flags.append("--repair")
    if disc:
        flags.append(disc_flag(run))
    semantic = is_semantic(run)
    if semantic:
        flags.append("--semantic")
    write_json(out / "eval-config.json", {"sha": revision(), "flags": flags})
    execute("consensus_run.py" if consensus or repair or disc else "binding_run.py" if binding else "validation.py", flags)
    pred = out / "flickr30k_generated_captions.json"
    flickr_val.check_predictions(pred, "val")
    if release_gpu:
        release_gpu()
    metrics = out / "metrics-fast.json"
    subprocess.run([sys.executable, str(ROOT / "tools/score.py"), str(pred), str(metrics)],
                   cwd=DATA, check=True)
    scores = json.loads(metrics.read_bytes())["scores_x100"]
    history.append({"epoch": epoch, "val_cider": scores["CIDEr"], "scores_x100": scores})
    if checkpoint_uploaded:
        # Never publish selection or rotate files ahead of a restorable full state.
        print(f"[Val] Epoch {epoch} CIDEr {scores['CIDEr']:.4f}. Drive confirmation pending.", flush=True)
        checkpoint_uploaded()
    if semantic:
        history[-1]["representation"] = json.loads((out / "representation.json").read_bytes())
        push(out, "representation.json")
    if consensus:
        rows = json.loads(pred.read_bytes())
        stats = {"mean_gate": sum(row["gate"] for row in rows)/len(rows),
                 "consensus_mass": sum(row["local_attention"][0] for row in rows)/len(rows)}
        history[-1]["local_attention"] = stats
        print("Validation local attention:", stats, flush=True)
    if repair:
        rows = json.loads(pred.read_bytes())
        stats = {"mean_gate": sum(row["gate"] for row in rows)/len(rows),
                 "mean_query_cosine": sum(row["query_cosine"] for row in rows)/len(rows)}
        history[-1]["repair"] = stats
        print("Validation query repair:", stats, flush=True)
    if disc and disc_flag(run) in ("--token-disc", "--relations"):
        rows = json.loads(pred.read_bytes())
        stats = dict(zip(("support","conflict","unknown"),
                         map(sum,zip(*(row["token_counts"] for row in rows)))))
        stats["mixed_retrievals"] = sum(row["mixed_retrievals"] for row in rows)
        by_class = {}
        for c,label in enumerate(("support","conflict","unknown")):
            hits,count = map(sum,zip(*(row["validation_mentions"][c] for row in rows)))
            by_class[label] = dict(hits=hits,n=count,rate=round(hits/count,5) if count else None)
        stats["reference_mentions"] = by_class
        history[-1]["token_discriminator"] = stats
        print("Validation token decisions:",stats,flush=True)
    elif disc:
        rows = json.loads(pred.read_bytes())
        stats = {"mean_abs_bias": sum(abs(x) for row in rows for x in row["attention_bias"])/(5*len(rows)),
                 "conflict_over_80": sum(p[1]>.8 for row in rows for p in row["disc_probs"])}
        history[-1]["discriminator"] = stats
        print("Validation discriminator:", stats, flush=True)
    if semantic or binding or consensus or repair or disc or is_srr(run):
        stats = repetition_stats(json.loads(pred.read_bytes()))
        history[-1]["repetition"] = stats
        print(f"Validation repetition: repeat5={stats['repeat5']}/{stats['images']} "
              f"single_word_loop={stats['single_word_loop']}/{stats['images']}", flush=True)
    if is_cpul(run):
        history[-1]["selection"] = json.loads((out / "selection.json").read_bytes())
        push(out, "selection.json")
    best = select_best(history)
    push(out, "eval-config.json", pred.name, metrics.name)
    if best["epoch"] == epoch:
        best["sha256"] = export_best(run, checkpoint)
    else:
        best["sha256"] = previous["sha256"]
    write_json(index, best)
    push(run, index.name)
    print(f"Epoch {epoch}: validation CIDEr {scores['CIDEr']:.4f} | "
          f"best epoch {best['epoch']}, CIDEr {best['val_cider']:.4f}", flush=True)


def binding_swap(run, best):
    """Post-selection sensitivity diagnostic. Never used for training or selection."""
    out = run / "validation-swap"
    out.mkdir(exist_ok=True)
    flags = memory_flags("val", best_weights(run, best), out) + ["--swap"]
    write_json(out / "eval-config.json", {"sha": revision(), "flags": flags})
    execute("binding_run.py", flags)
    pred = out / "flickr30k_generated_captions.json"
    flickr_val.check_predictions(pred, "val")
    metrics = out / "metrics-fast.json"
    subprocess.run([sys.executable, str(ROOT / "tools/score.py"), str(pred), str(metrics)],
                   cwd=DATA, check=True)
    clean = fetch(run / "validation" / f"epoch-{best['epoch']:03d}", pred.name)
    original = {r["image_name"]: r for r in json.loads(clean.read_bytes())}
    rows = json.loads(pred.read_bytes())
    affected = [r for r in rows if r["swapped_edges"]]
    scores = json.loads(metrics.read_bytes())["scores_x100"]
    result = {"images": len(rows), "images_swapped": len(affected),
              "changed_on_swapped": sum(r["prediction"] != original[r["image_name"]]["prediction"]
                                        for r in affected),
              "scores_x100": scores, "clean_minus_swap_cider": round(best["val_cider"] - scores["CIDEr"], 4)}
    push(out, pred.name, metrics.name, "eval-config.json")
    print("Validation binding sensitivity:", result, flush=True)
    return result


def consensus_control(run, best):
    """One extra validation pass at the winning epoch, holding all trained weights fixed."""
    out = run / "validation-no-evidence"
    out.mkdir(parents=True, exist_ok=True)
    flags = memory_flags("val", best_weights(run, best), out) + ["--no_evidence"]
    if is_disc(run):
        flags.append(disc_flag(run))
    if is_repair(run):
        flags.append("--repair")
    write_json(out / "eval-config.json", {"sha": revision(), "flags": flags})
    execute("consensus_run.py", flags)
    pred = out / "flickr30k_generated_captions.json"
    flickr_val.check_predictions(pred, "val")
    metrics = out / "metrics-fast.json"
    subprocess.run([sys.executable, str(ROOT / "tools/score.py"), str(pred), str(metrics)],
                   cwd=DATA, check=True)
    scores = json.loads(metrics.read_bytes())["scores_x100"]
    push(out, "eval-config.json", pred.name, metrics.name)
    if is_disc(run):
        if disc_flag(run)=="--relations":
            result = {"epoch":best["epoch"],"with_relations":best["scores_x100"],
                      "without_relations":scores,"token_filter":"on in both passes",
                      "delta_cider":round(best["val_cider"]-scores["CIDEr"],4)}
            selected = run / "validation" / f"epoch-{best['epoch']:03d}"
            original = selected / pred.name
            if not original.exists():
                original = fetch(selected,pred.name)
            execute("relation_audit.py",["--on",str(original),"--off",str(pred),"--out_dir",str(run)])
            result["audit"] = json.loads((run/"relation-audit.json").read_bytes())
            push(run,"relation-audit.csv","relation-audit.json")
            print("Best validation, relations on/off:",result,flush=True)
            return result
        result = {"epoch": best["epoch"], "with_filter": best["scores_x100"], "without_filter": scores,
                  "delta_cider": round(best["val_cider"] - scores["CIDEr"], 4)}
        print("Best validation, discriminator on/off:", result, flush=True)
        return result
    if is_repair(run):
        result = {"epoch": best["epoch"], "with_repair": best["scores_x100"],
                  "without_repair": scores, "delta_cider": round(best["val_cider"] - scores["CIDEr"], 4)}
        print("Best validation checkpoint, query repair on/off:", result, flush=True)
        return result
    # Score the retrieved sentence itself using the exact same bank and ranking as this run.
    source = run / "validation" / f"epoch-{best['epoch']:03d}"
    rows = json.loads(fetch(source, pred.name).read_bytes())
    direct = out / "consensus-only.json"
    write_json(direct, [dict(row, prediction=row["consensus"]) for row in rows])
    flickr_val.check_predictions(direct, "val")
    control = out / "consensus-metrics-fast.json"
    subprocess.run([sys.executable, str(ROOT / "tools/score.py"), str(direct), str(control)],
                   cwd=DATA, check=True)
    retrieval = json.loads(control.read_bytes())["scores_x100"]
    push(out, control.name)
    result = {"epoch": best["epoch"], "with_local": best["scores_x100"], "without_local": scores,
              "delta_cider": round(best["val_cider"] - scores["CIDEr"], 4),
              "retrieval_only": retrieval,
              "delta_vs_retrieval_cider": round(best["val_cider"] - retrieval["CIDEr"], 4)}
    print("Best validation checkpoint, local attention on/off:", result, flush=True)
    return result


def compare_flickr(run):
    """Freeze the validation choice before scoring any test predictions."""
    best = json.loads((run / "best.json").read_bytes())
    joint = is_joint(run)
    expected = JOINT_EPOCHS if joint else EPOCHS["flickr30k"]
    if run.name == REPAIR_EXTENSION:
        expected = REPAIR_PARENT["epoch"] + REPAIR_PARENT["extra_epochs"]
    if is_srr(run):
        expected = SRR_EPOCHS
    if len(best["history"]) != expected:
        raise SystemExit("Incomplete validation history. Refusing test evaluation.")
    # The immutable release and validation-selected reproduction were rescored
    # once with the same toolkit. Never load a checkpoint to compare numbers.
    registry = benchmarks.references()
    reference = registry["methods"]["IFCap-author"]["scores_x100"]
    baseline = registry["methods"]["repro-02"]["scores_x100"]
    report = {"selected_by": "validation CIDEr", "best_epoch": best["epoch"],
              "author_test_x100": reference, "repro_02_test_x100": baseline,
              "benchmark_date": registry["checked"], "test": {}}
    binding = is_binding(run)
    semantic = is_semantic(run)
    consensus = is_consensus(run)
    repair = is_repair(run)
    disc = is_disc(run)
    adapted = is_cpul(run) or joint or is_srr(run) or binding or semantic or consensus or repair or disc
    if disc:
        key = "validation_relations" if disc_flag(run)=="--relations" else "validation_discriminator"
        report[key] = consensus_control(run, best)
    if repair:
        report["validation_repair"] = consensus_control(run, best)
        if run.name == REPAIR_EXTENSION:
            parent_score = best["history"][REPAIR_PARENT["epoch"] - 1]["val_cider"]
            report["validation_gain_vs_repair_02"] = round(best["val_cider"] - parent_score, 4)
    if consensus:
        report["validation_local_attention"] = consensus_control(run, best)
    epochs = [best["epoch"]] if adapted else [best["epoch"], expected]
    for epoch in dict.fromkeys(epochs):
        args = argparse.Namespace(command="eval", dataset="flickr30k", run_id=run.name,
                                  epoch=epoch, full=True, debug=False)
        actual = evaluate(args, run)
        comparison = benchmarks.compare(actual)["methods"]
        delta = comparison["IFCap-author"]["delta_x100"]
        entry = {"scores_x100": actual, "delta_vs_author": delta,
                 "delta_vs_repro_02": comparison["repro-02"]["delta_x100"],
                 "delta_vs_paper": comparison["IFCap paper"]["delta_x100"],
                 "delta_vs_consensus": comparison["eval-consensus-01"]["delta_x100"]}
        if run.name == REPAIR_EXTENSION or disc:
            entry["delta_vs_repair_02"] = comparison["repair-02"]["delta_x100"]
        if disc and disc_flag(run)=="--relations":
            entry["delta_vs_token_01"] = comparison["token-01"]["delta_x100"]
        report["test"][str(epoch)] = entry
        if epoch == best["epoch"]:
            report["delta_vs_repro_02"] = entry["delta_vs_repro_02"]
        print(f"Epoch {epoch}: test CIDEr {actual['CIDEr']:.4f}, difference {delta['CIDEr']:+.4f}")
    if semantic:
        report["best_validation_representation"] = best["representation"]
    if binding:
        report["binding_swap_validation"] = binding_swap(run, best)
    if is_srr(run):
        selected = best_weights(run, best)
        probe = run / "validation-stress.json"
        execute("reliance_probe.py", ["--student", str(selected),
                "--device", DEVICE, "--language_model", str(MODELS / "gpt2"),
                "--retrieval", flickr_val.NAME, "--out", str(probe)])
        raw = json.loads(probe.read_bytes())
        report["validation_stress"] = {
            model: {branch: details["metrics"] for branch, details in branches.items()}
            for model, branches in raw.items()
        }
        push(run, probe.name)
    write_json(run / "comparison.json", report)
    push(run, "comparison.json")
    print("Test comparison:", run / "comparison.json")


def score_test(ds, pred, out, *, backup):
    """Test always uses all metrics. Validation and its controls stay fast."""
    metrics = out / "metrics.json"
    subprocess.run([sys.executable, str(ROOT / "tools/score.py"), str(pred), str(metrics),
                    "--full"], cwd=DATA, check=True)
    result = json.loads(metrics.read_bytes())
    scores = benchmarks.checked_scores(result, ds)
    # Keep the earlier six-score file for existing analysis scripts.
    fast = dict(result, scores_x100={k: scores[k] for k in benchmarks.FAST})
    write_json(out / "metrics-fast.json", fast)
    files = [metrics.name, "metrics-fast.json"]
    if ds == "flickr30k":
        label = out.relative_to(RUNS).as_posix() if backup else pred.name
        benchmarks.report(out, scores, label)
        files.extend(["benchmark.json", "benchmark.csv"])
    if backup:
        push(out, *files)
    print("Full test metrics:", metrics, flush=True)
    return scores


def evaluate(args, run):
    ds = args.dataset
    weight, prefix = RELEASE[ds]
    checkpoint = DATA / "checkpoints" / weight
    if args.command == "score":
        pred, = (DATA / "inference_result").rglob(prefix + "_generated_captions.json")
        out = HOME / "scores" / ds
        if ds == "flickr30k":
            flickr_val.check_predictions(pred, "test")
    else:
        if args.run_id:
            epoch = args.epoch
            names = listing(run)
            best = read_best(run) if ds == "flickr30k" and "best.json" in names else None
            if ds == "flickr30k" and epoch is None and not best:
                raise SystemExit("No validation winner available yet")
            if best and epoch in (None, best["epoch"]):
                epoch = best["epoch"]
                print("Best validation checkpoint, epoch", epoch)
                checkpoint = best_weights(run, best)
            else:
                checkpoint = restore(run, names, epoch)
            stem = f"epoch-{epoch:03d}" if epoch is not None else checkpoint.stem
            out = run / "eval" / stem / ds
        else:
            out = HOME / "baseline" / ds / revision()
        if args.debug:
            out = out / "one-image"
        out.mkdir(parents=True, exist_ok=True)
        if ds == "flickr30k" and args.run_id and not (run / "config.json").exists():
            fetch(run, "config.json")
        cpul = bool(args.run_id and is_cpul(run))
        threshold = None
        if cpul:
            row = next(r for r in read_best(run)["history"] if r["epoch"] == epoch)
            threshold = row["selection"]["threshold"]
        binding = bool(args.run_id and is_binding(run))
        consensus = bool(args.run_id and is_consensus(run))
        repair = bool(args.run_id and is_repair(run))
        disc = bool(args.run_id and is_disc(run))
        flags = memory_flags("test", checkpoint, out) if binding or consensus or repair or disc else validation_flags(
            ds, checkpoint, out, cpul=cpul, threshold=threshold, joint=bool(args.run_id and is_joint(run)))
        if repair:
            flags.extend(["--repair", "--released_base"])
        if disc:
            if disc_flag(run)=="--relations" and not all((run/n).is_file() for n in ("relations.npz","relations.json")):
                ensure_relations(run,listing(run))
            flags.extend([disc_flag(run), "--released_base"])
        if args.run_id and is_semantic(run):
            flags.append("--semantic")
        if args.debug:
            flags.append("--debug")
        write_json(out / "eval-config.json", {"sha": revision(), "flags": flags})
        execute("consensus_run.py" if consensus or repair or disc else "binding_run.py" if binding else "validation.py", flags)
        pred = out / (("overall" if ds == "nocaps" else ds) + "_generated_captions.json")
        if args.debug:
            print("One-image prediction:", pred)
            return
        if ds == "flickr30k":
            flickr_val.check_predictions(pred, "test")
        if args.run_id:
            push(out, "eval-config.json", *[p.name for p in out.glob("*_generated_captions.json")])
            if cpul:
                push(out, "selection.json")
    out.mkdir(parents=True, exist_ok=True)
    return score_test(ds, pred, out, backup=bool(args.run_id))


def released_test(run):
    """Evaluate only. Never train, publish to the source run or alter its selection."""
    source = RUNS / "flickr30k" / "consensus-01"
    if run != source.with_name(RELEASED_TEST):
        raise SystemExit("Unexpected output directory for the retrieval test")
    run.mkdir(parents=True, exist_ok=True)
    names = listing(run)
    print("Results:", run if LOCAL else remote_dir(run), flush=True)
    if "COMPLETE.json" in names:
        print("Already evaluated. Saved comparison:")
        print(fetch(run, "comparison.json").read_text(encoding="utf-8"))
        return
    sha = revision()
    if names and ("config.json" not in names or json.loads(fetch(run, "config.json").read_bytes())["sha"] != sha):
        raise SystemExit("Unexpected existing results. Use the original evaluation commit.")
    best = read_best(source)
    if best["epoch"] != 19 or best.get("sha256") != CONSENSUS_BEST:
        raise SystemExit("Expected the validated consensus-01 epoch 19 checkpoint")
    print("Evaluation only: consensus-01, epoch 19. Checking best.pt.", flush=True)
    checkpoint = best_weights(source, best)
    prepare(consensus_test=True)
    flags = memory_flags("test", checkpoint, run) + ["--released_base"]
    config = dict(sha=sha, dataset="flickr30k", source=source.name, epoch=19, sha256=CONSENSUS_BEST,
                  flags=flags, retrieval="IFCap released top5 + entity counts >=3; B/32 local 8 from top64")
    write_json(run / "config.json", config)
    (run / "versions.txt").write_text(
        "\n".join(f"{p}=={metadata.version(p)}" for p in ("torch", "transformers", "numpy", "tokenizers")),
        encoding="utf-8")
    push(run, "config.json", "versions.txt")
    pred = run / "flickr30k_generated_captions.json"
    recovered = pred.name in names
    if recovered:
        fetch(run, pred.name)
        print("Recovered completed predictions. Resuming scoring.", flush=True)
    else:
        with (run / "eval.log").open("w", encoding="utf-8") as log:
            execute("consensus_run.py", flags, log)
    flickr_val.check_predictions(pred, "test")
    if not recovered:
        push(run, "eval.log", pred.name)
    scores = score_test("flickr30k", pred, run, backup=True)
    benchmarks_data = benchmarks.references()
    registry = benchmarks_data["methods"]
    controls = benchmarks_data["retrieval_controls"]
    # Frozen references from the previous test and the CPU retrieval crossover.
    references = {"consensus_01_online": controls["consensus_01_epoch_19"]["online_b32"],
                  "ifcap_released_cpu": controls["ifcap_author_checkpoint_cpu"]["released"],
                  "repro_02": registry["repro-02"]["scores_x100"]["CIDEr"],
                  "author_predictions": registry["IFCap-author"]["scores_x100"]["CIDEr"]}
    deltas = {k: round(scores["CIDEr"] - v, 4) for k, v in references.items()}
    report = dict(source=source.name, best_epoch=19, test_images=1000, scores_x100=scores,
                  reference_cider=references, delta_cider=deltas)
    write_json(run / "comparison.json", report)
    push(run, "comparison.json")
    write_json(run / "COMPLETE.json", dict(sha=sha, source=source.name, epoch=19))
    push(run, "COMPLETE.json")
    print(f"Flickr30k test CIDEr {scores['CIDEr']:.4f}. Differences:", deltas, flush=True)
    print("Verified results:", run if LOCAL else remote_dir(run))


def main():
    os.environ.update(HF_HUB_OFFLINE="1", IFCAP_CLIP_DIR=str(MODELS))
    if len(sys.argv) == 3 and sys.argv[1] == "sync-epoch":
        sync_epoch(Path(sys.argv[2]).resolve())
        return
    if len(sys.argv) == 4 and sys.argv[1] == "sync-epoch":
        with os.fdopen(int(sys.argv[3]), "wb", buffering=0) as pipe:
            sync_epoch(Path(sys.argv[2]).resolve(), signal_ready=lambda: pipe.write(b"1"))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["setup", "auto", "run", "resume", "status", "logs", "eval", "score"])
    parser.add_argument("dataset", choices=RELEASE)
    parser.add_argument("run_id", nargs="?", help="Required for training, status and logs. Omit for author weights.")
    parser.add_argument("--full", action="store_true", help="Compatibility flag. Test always includes METEOR and SPICE.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--released-test", action="store_true", help="Evaluate consensus-01 with released prompts")
    mode.add_argument("--consensus", action="store_true", help="F_IDF local attention")
    mode.add_argument("--repair", action="store_true", help="Single-stage query reconstruction")
    mode.add_argument("--extend-repair", action="store_true", help="Continue repair-02 for 10 more epochs")
    mode.add_argument("--disc", action="store_true", help="Train grouped-text evidence discriminator")
    mode.add_argument("--relations", action="store_true", help="Read directed train text relations")
    mode.add_argument("--token-disc", action="store_true", help="Discriminate individual retrieval tokens")
    mode.add_argument("--semantic", action="store_true", help="One-stage shared representation adapter")
    mode.add_argument("--binding", action="store_true", help="Single-stage semantic binding memory")
    mode.add_argument("--cpul", action="store_true", help="Train CPUL on frozen repro-02")
    mode.add_argument("--joint", action="store_true", help="Jointly fine-tune IFCap and CPUL")
    mode.add_argument("--srr", action="store_true", help="Single-stage SRR with a new mapping network")
    parser.add_argument("--epoch", type=int, help="Select a completed epoch, numbered from 1")
    parser.add_argument("--debug", action="store_true", help="Generate a single caption without scoring")
    args = parser.parse_args()
    cmd, ds = args.command, args.dataset
    if args.disc and (cmd not in ("auto", "run", "resume") or ds != "flickr30k"
                      or not (args.run_id or "").startswith("disc-")):
        parser.error("Use --disc with a dedicated Flickr30k disc-* run ID")
    if cmd in ("auto", "run", "resume") and (args.run_id or "").startswith("disc-") and not args.disc:
        parser.error("A disc-* run requires --disc")
    if args.token_disc and (cmd not in ("auto","run","resume") or ds!="flickr30k"
                            or not (args.run_id or "").startswith("token-")):
        parser.error("Use --token-disc with a dedicated Flickr30k token-* run ID")
    if cmd in ("auto","run","resume") and (args.run_id or "").startswith("token-") and not args.token_disc:
        parser.error("A token-* run requires --token-disc")
    if args.relations and (cmd not in ("auto","run","resume") or ds!="flickr30k"
                           or not (args.run_id or "").startswith("relations-")):
        parser.error("Use --relations with a dedicated Flickr30k relations-* run ID")
    if cmd in ("auto","run","resume") and (args.run_id or "").startswith("relations-") and not args.relations:
        parser.error("A relations-* run requires --relations")
    args.disc = args.disc or args.token_disc or args.relations
    if args.released_test:
        if ((cmd, ds, args.run_id) != ("auto", "flickr30k", RELEASED_TEST)
                or args.epoch is not None or args.debug or args.full):
            parser.error("Use all flickr30k eval-consensus-01 --released-test")
        return released_test(RUNS / ds / RELEASED_TEST)
    if args.run_id == RELEASED_TEST and cmd not in ("status", "logs"):
        parser.error("This evaluation ID requires --released-test")
    if args.extend_repair:
        if cmd not in ("auto", "run", "resume") or (ds, args.run_id) != ("flickr30k", REPAIR_EXTENSION):
            parser.error(f"Use all flickr30k {REPAIR_EXTENSION} --extend-repair")
        args.repair = True
    elif args.run_id == REPAIR_EXTENSION and cmd in ("auto", "run", "resume"):
        parser.error(f"{REPAIR_EXTENSION} requires --extend-repair")
    if args.repair and (cmd not in ("auto", "run", "resume") or ds != "flickr30k"
                        or not (args.run_id or "").startswith("repair-")):
        parser.error("Use --repair with a dedicated Flickr30k repair-* run ID")
    if cmd in ("auto", "run", "resume") and (args.run_id or "").startswith("repair-") and not args.repair:
        parser.error("A repair-* run requires --repair")
    if args.consensus and (cmd not in ("auto", "run", "resume") or ds != "flickr30k"
                           or not (args.run_id or "").startswith("consensus-")):
        parser.error("Use --consensus with a dedicated Flickr30k consensus-* run ID")
    if cmd in ("auto", "run", "resume") and (args.run_id or "").startswith("consensus-") and not args.consensus:
        parser.error("A consensus-* run requires --consensus")
    if args.semantic and (cmd not in ("auto", "run", "resume") or ds != "flickr30k"
                          or not (args.run_id or "").startswith("semantic-")):
        parser.error("Use --semantic with a dedicated Flickr30k semantic-* run ID")
    if cmd in ("auto", "run", "resume") and (args.run_id or "").startswith("semantic-") and not args.semantic:
        parser.error("A semantic-* run requires --semantic")
    if args.binding and (cmd not in ("auto", "run", "resume") or ds != "flickr30k"
                         or not (args.run_id or "").startswith("binding-")):
        parser.error("Use --binding with a dedicated Flickr30k binding-* run ID")
    if args.srr and (cmd not in ("auto", "run", "resume") or ds != "flickr30k"
                     or args.run_id == CPUL_BASE["run"]):
        parser.error("Use --srr with a separate Flickr30k training run ID.")
    if args.joint and (cmd not in ("auto", "run", "resume") or ds != "flickr30k"
                       or args.run_id in (CPUL_BASE["run"], "cpul-01", "cpul-joint-01")):
        parser.error("Use --joint with a new Flickr30k training run ID.")
    if args.cpul and (cmd not in ("auto", "run", "resume") or ds != "flickr30k"
                      or args.run_id == CPUL_BASE["run"]):
        parser.error("Use --cpul with a separate Flickr30k training run ID.")
    if args.run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
        parser.error("Use letters, digits, underscores and hyphens for the run ID.")
    if cmd in ("setup", "score") and args.run_id:
        parser.error("This command takes only the dataset.")
    if cmd in ("auto", "run", "resume", "status", "logs") and (not args.run_id or ds == "nocaps"):
        parser.error("Provide coco or flickr30k and a run ID. NoCaps is evaluation only.")
    if args.epoch is not None and (cmd != "eval" or not args.run_id or args.epoch < 1):
        parser.error("--epoch requires eval with a run ID and a positive epoch number.")
    if cmd == "setup":
        setup_data(ds)
        return
    run = RUNS / ("coco" if ds == "nocaps" else ds) / (args.run_id or "release")
    if cmd == "auto":
        train(ds, run, resume=None, cpul=args.cpul, joint=args.joint, srr=args.srr,
              binding=args.binding, semantic=args.semantic, consensus=args.consensus, repair=args.repair, disc=args.disc)
    elif cmd == "status":
        names = listing(run)
        print("Completed:", "COMPLETE.json" in names, "Verified epochs:", verified_epochs(names))
        if "best.json" in names:
            best = read_best(run)
            print("Best epoch:", best["epoch"], "Validation CIDEr:", best["val_cider"])
    elif cmd == "logs":
        log = run / "train.log"
        if not log.exists():
            fetch(run, "train.log")
        os.execlp("tail", "tail", "-n", "50", "-F", str(log))
    elif not (DATA / "inference_result").is_dir():
        parser.error("Run setup first.")
    elif cmd in ("eval", "score"):
        evaluate(args, run)
    else:
        train(ds, run, cmd == "resume", cpul=args.cpul, joint=args.joint, srr=args.srr,
              binding=args.binding, semantic=args.semantic, consensus=args.consensus, repair=args.repair, disc=args.disc)


if __name__ == "__main__":
    main()
