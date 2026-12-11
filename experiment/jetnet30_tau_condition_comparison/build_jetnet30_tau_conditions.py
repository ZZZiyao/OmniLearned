"""Build a lightweight JetNet30 view with tau21/tau32 in global.

The new column order is [original 0, original 1, tau21, tau32,
original multiplicity]. Tau ratios use beta=1 and exclusive-kt axes with
FastJet R=0.8, matching the JetNet30 diagnostics scripts. Particle data,
labels and original global columns remain in the original HDF5 files; the
view uses HDF5 external links and a virtual global dataset.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import fastjet
import h5py
import numpy as np


SPLITS = ("train", "val", "test")


def tau_ratios(cloud: np.ndarray, count: int, jet_def) -> tuple[float, float]:
    if count < 3:
        raise ValueError(f"Need at least three particles for tau32, got {count}")
    particles = np.asarray(cloud[:count], dtype=np.float64)
    eta, phi = particles[:, 0], particles[:, 1]
    with np.errstate(over="raise", invalid="raise"):
        pt = np.exp(particles[:, 2])
        px = pt * np.cos(phi)
        py = pt * np.sin(phi)
        pz = pt * np.sinh(eta)
        energy = pt * np.cosh(eta)
    if not np.isfinite(particles).all() or not np.isfinite(energy).all():
        raise ValueError("Nonfinite particle input")
    sequence = fastjet.ClusterSequence(
        [
            fastjet.PseudoJet(float(a), float(b), float(c), float(d))
            for a, b, c, d in zip(px, py, pz, energy, strict=True)
        ],
        jet_def,
    )
    taus = []
    for n_axes in (1, 2, 3):
        axes = sequence.exclusive_jets(n_axes)
        axis_eta = np.asarray([axis.eta() for axis in axes])
        axis_phi = np.asarray([axis.phi() for axis in axes])
        delta_phi = (phi[:, None] - axis_phi[None, :] + np.pi) % (2 * np.pi) - np.pi
        distance = np.hypot(eta[:, None] - axis_eta[None, :], delta_phi)
        taus.append(float(np.sum(pt * distance.min(axis=1)) / pt.sum()))
    # A zero denominator is possible for degenerate jets; zero is finite for training.
    return (taus[1] / taus[0] if taus[0] > 0 else 0.0,
            taus[2] / taus[1] if taus[1] > 0 else 0.0)


def copy_split(source_root: Path, output_root: Path, split: str, chunk: int) -> None:
    source = source_root / "jetnet30" / split
    destination = output_root / "jetnet30" / split
    building = destination.with_name(split + ".building")
    manifest = json.loads((source / "file_manifest.json").read_text())
    if destination.exists() or building.exists():
        raise FileExistsError(f"Destination or unfinished build already exists: {destination}")
    building.mkdir(parents=True)
    shutil.copy2(source / "file_index.npy", building / "file_index.npy")
    jet_def = fastjet.JetDefinition(fastjet.kt_algorithm, 0.8)
    new_manifest = []
    for entry in manifest:
        source_file = source / entry["name"]
        output_file = building / entry["name"]
        sidecar_name = Path(entry["name"]).stem + "_tau.sidecar"
        sidecar_file = building / sidecar_name
        # Virtual sources must point to the final path after the split is renamed.
        sidecar_final = destination / sidecar_name
        with h5py.File(source_file, "r") as original:
            if original["data"].shape[1:] != (30, 4):
                raise ValueError(f"Unexpected particle shape: {source_file}")
            if original["global"].shape != (len(original["data"]), 3):
                raise ValueError(f"Unexpected global shape: {source_file}")
            old_global = original["global"]
            with h5py.File(sidecar_file, "x") as sidecar:
                tau_data = sidecar.create_dataset(
                    "tau", shape=(len(old_global), 2), dtype="f4",
                )
                for start in range(0, len(old_global), chunk):
                    stop = min(start + chunk, len(old_global))
                    clouds = original["data"][start:stop]
                    conditions = old_global[start:stop]
                    counts = np.rint(conditions[:, -1] * 100).astype(np.int64)
                    actual = np.count_nonzero(clouds[:, :, 2] != 0, axis=1)
                    if not np.array_equal(counts, actual):
                        raise ValueError(
                            f"Multiplicity mismatch in {source_file}, rows {start}:{stop}"
                        )
                    tau_chunk = np.empty((stop - start, 2), dtype=np.float32)
                    for i, (cloud, count) in enumerate(zip(clouds, counts, strict=True)):
                        tau_chunk[i] = tau_ratios(cloud, int(count), jet_def)
                    if not np.isfinite(tau_chunk).all():
                        raise ValueError(f"Nonfinite tau condition in {source_file}")
                    tau_data[start:stop] = tau_chunk
                    print(f"{split}: {stop}/{len(old_global)}", flush=True)
            global_source = h5py.VirtualSource(
                str(source_file.resolve()), "global", shape=old_global.shape
            )
            tau_source = h5py.VirtualSource(
                str(sidecar_final), "tau", shape=(len(old_global), 2)
            )
            layout = h5py.VirtualLayout(shape=(len(old_global), 5), dtype="f4")
            layout[:, :2] = global_source[:, :2]
            layout[:, 2:4] = tau_source[:, :]
            layout[:, 4] = global_source[:, 2]
            with h5py.File(output_file, "x") as output:
                for key in original:
                    if key != "global":
                        output[key] = h5py.ExternalLink(str(source_file.resolve()), key)
                output.attrs.update(original.attrs)
                output.attrs["global_columns"] = np.asarray(
                    ["original_0", "original_1", "tau21", "tau32", "multiplicity"],
                    dtype=h5py.string_dtype(),
                )
                output.attrs["tau_definition"] = (
                    "beta=1; exclusive-kt axes; FastJet R=0.8; "
                    "tau21=tau2/tau1; tau32=tau3/tau2; zero for zero denominator"
                )
                new_global = output.create_virtual_dataset("global", layout, fillvalue=np.nan)
                new_global.attrs.update(old_global.attrs)
        stat = output_file.stat()
        new_manifest.append({**entry, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    (building / "file_manifest.json").write_text(json.dumps(new_manifest, indent=2) + "\n")
    building.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/pscratch/sd/x/xziyao/omnilearned_data"))
    parser.add_argument("--output", type=Path, default=Path("/pscratch/sd/x/xziyao/omnilearned_data_tau"))
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--chunk", type=int, default=1024)
    args = parser.parse_args()
    if args.chunk < 1 or args.source.resolve() == args.output.resolve():
        parser.error("--chunk must be positive and --output must differ from --source")
    for split in SPLITS if args.split == "all" else (args.split,):
        copy_split(args.source, args.output, split, args.chunk)


if __name__ == "__main__":
    main()
