"""Validate complete ordinary JetNet30 generation before marking it reusable."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--selection", default="")
    parser.add_argument("--read-only", action="store_true")
    args = parser.parse_args()

    source = Path("/pscratch/sd/x/xziyao/omnilearned_data_tau/jetnet30/test/test_30.h5")
    with h5py.File(source) as original:
        total = len(original["data"])
        source_conditions = original["global"][:]
        source_labels = original["pid"][:].reshape(-1)
    expected = (
        np.load(args.selection, allow_pickle=False).astype(np.int64)
        if args.selection else np.arange(total, dtype=np.int64)
    )
    outputs = sorted(args.outdir.glob(f"generated_{args.tag}_rank*.h5"))
    if not outputs:
        raise FileNotFoundError(f"No generated output for {args.tag} in {args.outdir}")
    if [p.stem.rsplit("rank", 1)[-1] for p in outputs] != [str(i) for i in range(len(outputs))]:
        raise ValueError(f"Incomplete rank files for {args.tag}")
    all_rows = []
    for output in outputs:
        with h5py.File(output) as generated:
            rows = generated["source_row"][:].reshape(-1)
            if any(len(generated[key]) != len(rows) for key in ("data", "pid", "global")):
                raise ValueError(f"Incomplete output in {output}")
            if generated.attrs.get("nsteps") != 10 or generated.attrs.get("solver") != "midpoint":
                raise ValueError(f"Wrong solver settings in {output}")
            if generated["global"].shape[1] != 5:
                raise ValueError(f"Expected five global conditions in {output}")
            if not np.array_equal(generated["global"][:], source_conditions[rows]):
                raise ValueError(f"Conditions differ from the source test rows in {output}")
            if not np.array_equal(generated["pid"][:].reshape(-1), source_labels[rows]):
                raise ValueError(f"Jet labels differ from the source test rows in {output}")
            all_rows.append(rows)
    if not np.array_equal(np.concatenate(all_rows), expected):
        raise ValueError(f"Source rows differ from expected selection in {args.outdir}")
    details = {
        "case": args.case,
        "tag": args.tag,
        "events": int(len(expected)),
        "source": str(source),
        "selection": args.selection or "full test",
        "solver": "midpoint",
        "nsteps": 10,
        "weights": "EMA",
        "outputs": [str(p) for p in outputs],
    }
    if not args.read_only:
        marker = args.outdir / "validated.json"
        marker.write_text(json.dumps(details, indent=2) + "\n")
    print(f"Validated {args.case}: {len(expected):,} events across {len(outputs)} file(s)", flush=True)


if __name__ == "__main__":
    main()
