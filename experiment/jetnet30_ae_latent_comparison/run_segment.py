"""Run one bounded AE training segment, resuming the latest complete epoch."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--max-run-minutes", type=int, default=280)
    args = parser.parse_args()
    if args.max_run_minutes < 1:
        parser.error("max-run-minutes must be positive")
    base = yaml.safe_load(args.config.read_text())
    if base.get("mode") != "encoder" or base.get("dataset") != "jetnet30":
        raise ValueError("Segment runner only accepts pure JetNet30 encoder configs")
    outdir = Path(base["outdir"])
    tag = base["save_tag"]
    latest = outdir / f"best_model_{tag}_latest.pth"
    if outdir.exists() and not latest.is_file():
        raise FileExistsError(f"Existing run directory lacks a resumable latest checkpoint: {outdir}")
    config = dict(base)
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        previous = saved["config"]
        for key in ("mode", "dataset", "path", "num_feat", "num_part",
                    "num_tokens", "latent_dim", "size", "batch", "epoch", "save_tag", "outdir"):
            if previous.get(key) != base.get(key):
                raise ValueError(f"Resume config changed {key}: {previous.get(key)!r} -> {base.get(key)!r}")
        if saved["epoch"] >= base["epoch"]:
            print(f"{tag}: already complete at epoch {saved['epoch']}; no training needed", flush=True)
            return
        config["resuming"] = True
        print(f"{tag}: resuming from epoch {saved['epoch']}/{base['epoch']}", flush=True)
    else:
        config["resuming"] = False
        print(f"{tag}: starting from scratch", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"{tag}_segment_") as directory:
        config_file = Path(directory) / "effective.yaml"
        config_file.write_text(yaml.safe_dump(config, sort_keys=False))
        subprocess.run(
            ["bash", str(ROOT / "shell/run.sh"), str(config_file),
             "--max-run-minutes", str(args.max_run_minutes)],
            cwd=ROOT, check=True,
        )


if __name__ == "__main__":
    main()
