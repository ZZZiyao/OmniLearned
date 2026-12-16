"""Check all six YAMLs against the current JetNet30 encoder baseline."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
baseline = yaml.safe_load((ROOT / "configs/jetnet30_small_encoder_scratch.yaml").read_text())
allowed = {"path", "outdir", "save_tag", "num_tokens", "latent_dim", "epoch"}
seen = {"outdir": set(), "save_tag": set()}
for name, tokens, width in (
    ("AE_2x2", 2, 2), ("AE_2x4", 2, 4), ("AE_2x8", 2, 8),
    ("AE_4x2", 4, 2), ("AE_4x4", 4, 4), ("AE_4x8", 4, 8),
):
    config = yaml.safe_load((HERE / f"{name}.yaml").read_text())
    different = {key for key in baseline.keys() | config.keys()
                 if baseline.get(key) != config.get(key)}
    assert different <= allowed, (name, different - allowed)
    assert config["mode"] == "encoder" and config["num_feat"] == 4
    assert config["num_tokens"] == tokens
    assert config.get("latent_dim", 4) == width
    assert config["epoch"] == 50
    assert Path(config["path"], "jetnet30/train/train_30.h5").is_file()
    assert Path(config["path"], "jetnet30/val/val_30.h5").is_file()
    assert Path(config["path"], "jetnet30/test/test_30.h5").is_file()
    for key in seen:
        assert config[key] not in seen[key], (key, config[key])
        seen[key].add(config[key])
    assert not Path(config["outdir"]).exists(), f"Run directory already exists: {config['outdir']}"
    print(f"{name}: {tokens}x{width}; runnable")
print("Baseline options and split paths checked; all output paths and tags are unique.")
