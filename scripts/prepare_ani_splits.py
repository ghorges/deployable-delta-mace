#!/usr/bin/env python3
"""Extract molecular-graph XYZ splits and nested coupled-cluster training subsets."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

SUBSET_FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50)


def extract_xyz_splits_and_subsets(h5_path: Path, manifest_path: Path, out_root: Path, seed: int) -> dict:
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq
    from delta_mace.data import HA_TO_EV, fit_atomic_e0_least_squares, write_extxyz_frame

    rows = pq.read_table(manifest_path).to_pylist()
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[str(r["group"])].append(r)

    xyz_dir = out_root / "xyz"
    xyz_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        (ds, sp): (xyz_dir / f"{ds}_{sp}.xyz").open("w", encoding="utf-8", newline="\n")
        for ds in ("dft", "cc", "delta")
        for sp in ("train", "valid", "test")
    }
    try:
        with h5py.File(h5_path, "r") as h5:
            for gname in sorted(grouped.keys()):
                g = h5[gname]
                nums = np.asarray(g["atomic_numbers"][()], dtype=int)
                coords = np.asarray(g["coordinates"][()], dtype=np.float64)
                dft_e = np.asarray(g["wb97x_dz.energy"][()], dtype=np.float64) * HA_TO_EV
                cc_e = np.asarray(g["ccsd(t)_cbs.energy"][()], dtype=np.float64) * HA_TO_EV
                dft_f = np.asarray(g["wb97x_dz.forces"][()], dtype=np.float64) * HA_TO_EV

                for r in grouped[gname]:
                    i = int(r["index"])
                    sp = r["split"]
                    gid = str(r["graph_id"])
                    write_extxyz_frame(
                        handles[("dft", sp)], nums, coords[i], float(dft_e[i]), dft_f[i],
                        graph_id=gid, source_group=gname, source_index=i,
                    )
                    write_extxyz_frame(
                        handles[("cc", sp)], nums, coords[i], float(cc_e[i]), None,
                        graph_id=gid, source_group=gname, source_index=i,
                    )
                    write_extxyz_frame(
                        handles[("delta", sp)], nums, coords[i], float(cc_e[i] - dft_e[i]), None,
                        graph_id=gid, source_group=gname, source_index=i,
                    )
    finally:
        for fh in handles.values():
            fh.close()

    train_rows = [r for r in rows if r["split"] == "train"]
    unique_train_graphs = sorted({str(r["graph_id"]) for r in train_rows})
    rng = random.Random(seed)
    rng.shuffle(unique_train_graphs)

    subset_summary = {}
    for frac in SUBSET_FRACTIONS:
        tag = f"pct{int(round(frac * 100)):02d}"
        n_g = max(1, int(round(frac * len(unique_train_graphs))))
        chosen = set(unique_train_graphs[:n_g])
        sub_rows = [r for r in train_rows if str(r["graph_id"]) in chosen]

        sub_dir = out_root / "subsets" / tag
        sub_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(sub_rows), sub_dir / "train_manifest.parquet")

        e0_cc = fit_atomic_e0_least_squares(h5_path, sub_rows, "cc")
        e0_delta = fit_atomic_e0_least_squares(h5_path, sub_rows, "delta")
        (sub_dir / "references_cc.json").write_text(json.dumps({"target": "cc", "fraction": frac, "e0s_eV": e0_cc}, indent=2), encoding="utf-8")
        (sub_dir / "references_delta.json").write_text(json.dumps({"target": "delta", "fraction": frac, "e0s_eV": e0_delta}, indent=2), encoding="utf-8")
        subset_summary[tag] = {
            "fraction": frac,
            "train_graphs": n_g,
            "train_configs": len(sub_rows),
            "e0_cc_eV": e0_cc,
            "e0_delta_eV": e0_delta,
        }

    (out_root / "nested_subsets_e0_summary.json").write_text(json.dumps(subset_summary, indent=2), encoding="utf-8")
    return subset_summary


def main() -> int:
    from delta_mace.data import build_molecular_graph_manifest

    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", type=Path, required=True, help="Path to ani1x-release.h5")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "molecular_graph")
    parser.add_argument("--manifest", type=Path, help="Existing molecular_graph_split.parquet to reuse")
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--max-force-ev-per-a", type=float, default=10.0)
    args = parser.parse_args()

    if args.manifest and args.manifest.exists():
        manifest_p = args.manifest
    else:
        build_molecular_graph_manifest(
            args.h5, args.out_dir, seed=args.seed, max_force_eV_per_A=args.max_force_ev_per_a
        )
        manifest_p = args.out_dir / "molecular_graph_split.parquet"

    summary = extract_xyz_splits_and_subsets(args.h5, manifest_p, args.out_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
