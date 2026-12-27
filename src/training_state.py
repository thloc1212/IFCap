"""Epoch-boundary checkpoints for the optional Molab runner."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch


def save_epoch(directory, epoch, loss, model, optimizer, scheduler, scaler):
    root = Path(directory)
    name = f"epoch-{epoch:03d}"
    path = root / (name + ".pt")
    np_state = list(np.random.get_state())
    np_state[1] = np_state[1].tolist()
    state = {
        "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "random": random.getstate(), "numpy": np_state, "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    tmp = path.with_suffix(".pt.part")
    torch.save(state, tmp)
    os.replace(tmp, path)
    path.with_suffix(".json").write_text(
        json.dumps({"epoch": epoch, "mean_loss": loss}, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    launcher = Path(__file__).resolve().parents[1] / "tools" / "molab.py"
    epochs = os.environ.get("IFCAP_ASYNC_EPOCHS")
    if epochs:
        from epoch_sync import backup
        backup.submit(launcher, path, final=epoch >= int(epochs))
    else:
        subprocess.run([sys.executable, str(launcher), "sync-epoch", str(path)], check=True)


def restore_epoch(path, model, optimizer, scheduler, scaler):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["random"])
    np.random.set_state(tuple(state["numpy"]))
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    return state["epoch"]
