"""Create reproducible JetNet30 tau-band row selections without copying jets."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = Path("/pscratch/sd/x/xziyao/omnilearned_data_tau/jetnet30")
OUTPUT = HERE / "outputs" / "selections"
SPLITS = ("train", "val", "test")
AXES = {"tau21": 2, "tau32": 3}
SEED = 20261202


def source_signature() -> dict:
    result = {}
    for split in SPLITS:
        folder = DATA / split
        manifest = folder / "file_manifest.json"
        index = folder / "file_index.npy"
        h5 = folder / f"{split}_30.h5"
        entries = json.loads(manifest.read_text())
        if len(entries) != 1 or entries[0]["name"] != h5.name:
            raise ValueError(f"Expected one indexed JetNet30 file in {folder}")
        result[split] = {
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
            "view_mtime_ns": h5.stat().st_mtime_ns,
            "view_size": h5.stat().st_size,
            "events": entries[0]["events"],
        }
    return result


def read_split(split: str, expected: int) -> tuple[np.ndarray, np.ndarray]:
    folder = DATA / split
    index = np.load(folder / "file_index.npy", mmap_mode="r", allow_pickle=False)
    if index.shape != (expected, 2) or np.any(index[:, 0] != 0) or not np.array_equal(
        index[:, 1], np.arange(expected)
    ):
        raise ValueError(f"Unexpected index order in {folder}")
    with h5py.File(folder / f"{split}_30.h5") as source:
        tau = np.asarray(source["global"][:, 2:4], dtype=np.float64)
        labels = np.asarray(source["pid"], dtype=np.int64).reshape(-1)
    if tau.shape != (expected, 2) or labels.shape != (expected,):
        raise ValueError(f"Unexpected condition/label shape in {folder}")
    if not np.isfinite(tau).all() or not np.isin(labels, np.arange(5)).all():
        raise ValueError(f"Invalid tau or class label in {folder}")
    return tau, labels


def save_rows(name: str, split: str, rows: np.ndarray) -> None:
    if len(rows) == 0 or not np.all(rows[1:] > rows[:-1]):
        raise ValueError(f"Empty or unordered selection: {name}/{split}")
    destination = OUTPUT / name / f"{split}.npy"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, rows.astype(np.int32, copy=False), allow_pickle=False)
    temporary.replace(destination)


def build(signature: dict) -> dict:
    train_tau, train_labels = read_split("train", signature["train"]["events"])
    thresholds = {
        name: {
            str(label): np.quantile(train_tau[train_labels == label, column - 2], [1 / 3, 2 / 3]).tolist()
            for label in range(5)
        }
        for name, column in AXES.items()
    }
    result = {"source": signature, "seed": SEED, "thresholds": thresholds, "counts": {}}
    rng = np.random.default_rng(SEED)
    for split in SPLITS:
        tau, labels = (train_tau, train_labels) if split == "train" else read_split(
            split, signature[split]["events"]
        )
        bands = {}
        for name, column in AXES.items():
            assigned = np.empty(len(labels), dtype=np.int8)
            for label in range(5):
                rows = labels == label
                assigned[rows] = np.searchsorted(
                    thresholds[name][str(label)], tau[rows, column - 2], side="right"
                )
            bands[name] = assigned
            for band, suffix in enumerate(("low", "middle", "high")):
                selected = np.flatnonzero(assigned == band)
                run = f"{name}_{suffix}"
                save_rows(run, split, selected)
                result["counts"].setdefault(run, {})[split] = int(len(selected))
        if split == "train":
            chosen = np.zeros(len(labels), dtype=bool)
            for label in range(5):
                for band21 in range(3):
                    for band32 in range(3):
                        cell = np.flatnonzero(
                            (labels == label)
                            & (bands["tau21"] == band21)
                            & (bands["tau32"] == band32)
                        )
                        n = len(cell) // 3
                        if n:
                            chosen[rng.choice(cell, size=n, replace=False)] = True
            selected = np.flatnonzero(chosen)
            save_rows("random_third", "train", selected)
            result["counts"]["random_third"] = {"train": int(len(selected))}
    return result


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    signature = source_signature()
    metadata = OUTPUT / "metadata.json"
    expected = [
        OUTPUT / f"{axis}_{band}" / f"{split}.npy"
        for axis in AXES
        for band in ("low", "middle", "high")
        for split in SPLITS
    ] + [OUTPUT / "random_third" / "train.npy"]

    def verify() -> bool:
        if not metadata.exists():
            return False
        saved = json.loads(metadata.read_text())
        if saved.get("source") != signature:
            raise RuntimeError("Tau source changed; inspect and rebuild selections explicitly")
        missing = [str(path) for path in expected if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Selection metadata exists but files are missing: {missing}")
        print("Verified existing tau selections", flush=True)
        return True

    if verify():
        return
    lock_dir = OUTPUT / ".build_lock"
    for _ in range(60):
        try:
            lock_dir.mkdir()
            break
        except FileExistsError:
            if verify():
                return
            time.sleep(2)
    else:
        raise TimeoutError(f"Timed out waiting for selection build: {lock_dir}")
    try:
        if verify():
            return
        record = build(signature)
        temporary = metadata.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(metadata)
        print(json.dumps(record["counts"], indent=2), flush=True)
    finally:
        lock_dir.rmdir()


if __name__ == "__main__":
    main()
