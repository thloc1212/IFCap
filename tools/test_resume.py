"""CPU integration test. No credentials, data downloads or Drive writes."""
from pathlib import Path
import os
import random
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from training_state import restore_epoch, save_epoch


def test_resume():
    with tempfile.TemporaryDirectory() as folder:
        os.environ.update(IFCAP_LOCAL_ONLY="1", IFCAP_HOME=folder)
        import molab

        run = Path(folder).resolve() / "runs" / "coco" / "test"
        run.mkdir(parents=True)
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        params = (model, optimizer, scheduler, scaler)
        model(torch.ones(2, 2)).sum().backward()
        optimizer.step()
        scheduler.step()
        weight = model.weight.detach().clone()
        save_epoch(run, 1, 0.35, *params)
        expected = (random.random(), np.random.rand(), torch.rand(1).item())
        model.weight.data.zero_()
        optimizer.state.clear()
        scheduler.step()
        (run / "epoch-002.pt").write_bytes(b"incomplete")
        path = molab.restore(run, molab.listing(run))
        assert path.name == "epoch-001.pt"
        assert restore_epoch(path, *params) == 1
        assert torch.equal(weight, model.weight)
        assert len(optimizer.state) == 2 and scheduler.last_epoch == 1
        assert expected == (random.random(), np.random.rand(), torch.rand(1).item())
        path.write_bytes(b"corrupt")
        try:
            molab.restore(run, molab.listing(run))
        except SystemExit:
            pass
        else:
            raise AssertionError("Corrupt checkpoint accepted")


if __name__ == "__main__":
    test_resume()
    print("Resume test passed")
