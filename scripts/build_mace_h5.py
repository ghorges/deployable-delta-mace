#!/usr/bin/env python3
"""Generate pre-sharded MACE HDF5 datasets and neighbor statistics from XYZ splits."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_mace_prep_cmd() -> list[str]:
    exe = shutil.which("mace_prepare_data")
    if exe:
        return [exe]
    return [sys.executable, "-m", "mace.cli.preprocess_data"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MACE HDF5 shards for dft, cc, or delta targets.")
    parser.add_argument("--target", choices=["dft", "cc", "delta"], required=True)
    parser.add_argument("--xyz-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "molecular_graph" / "xyz")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "mace_h5" / "molecular_graph")
    parser.add_argument("--references", type=Path)
    parser.add_argument("--num-process", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260828)
    args = parser.parse_args()

    ref_path = args.references or (REPO_ROOT / "manifests" / f"references_{args.target}.json")
    refs = json.loads(ref_path.read_text(encoding="utf-8"))["e0s_eV"]
    e0s = "{" + ", ".join(f"{k}: {v:.16g}" for k, v in sorted(refs.items(), key=lambda kv: int(kv[0]))) + "}"

    target_out = args.out_dir / args.target
    target_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        *resolve_mace_prep_cmd(),
        f"--train_file={args.xyz_dir / f'{args.target}_train.xyz'}",
        f"--valid_file={args.xyz_dir / f'{args.target}_valid.xyz'}",
        f"--test_file={args.xyz_dir / f'{args.target}_test.xyz'}",
        f"--h5_prefix={target_out / f'{args.target}_'}",
        "--r_max=5.0",
        "--energy_key=REF_energy",
        f"--E0s={e0s}",
        "--compute_statistics",
        f"--num_process={args.num_process}",
        f"--seed={args.seed}",
    ]
    if args.target == "dft":
        cmd.append("--forces_key=REF_forces")
    else:
        cmd.append("--scaling=no_scaling")

    print(" ".join(cmd))
    return subprocess.call(cmd, cwd=REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
