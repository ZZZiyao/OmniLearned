"""Two one-epoch GPU segments; verify exact resume and uninterrupted loss history."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "AE_2x2.yaml"
with tempfile.TemporaryDirectory(
    prefix="jetnet_ae_resume_smoke_", dir="/pscratch/sd/x/xziyao"
) as folder:
    run_dir = Path(folder)
    c = yaml.safe_load(SOURCE.read_text())
    c.update({
        "outdir": str(run_dir / "checkpoints"),
        "save_tag": "jetnet_ae_resume_smoke",
        "epoch": 2,
        "batch": 2,
        "iterations": 1,
        "val_iterations": 1,
        "num_workers": 0,
        "persistent_workers": False,
    })
    config = run_dir / "config.yaml"
    config.write_text(yaml.safe_dump(c))
    latest = Path(c["outdir"]) / "best_model_jetnet_ae_resume_smoke_latest.pth"
    history = Path(c["outdir"]) / "training_jetnet_ae_resume_smoke.json"
    for expected_epoch in (1, 2):
        subprocess.run(
            ["python", "-B", str(HERE / "run_segment.py"), str(config),
             "--max-run-minutes", "1"], check=True,
        )
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        logged = json.loads(history.read_text())
        assert saved["epoch"] == expected_epoch, saved["epoch"]
        for key in ("train_loss", "val_loss", "train_loss_ot", "val_loss_ot",
                    "train_loss_emd", "val_loss_emd", "train_loss_met_ht", "val_loss_met_ht"):
            assert len(logged[key]) == expected_epoch and all(value is not None for value in logged[key]), key
        print(f"Segment {expected_epoch}: checkpoint epoch and all train/val histories OK", flush=True)
