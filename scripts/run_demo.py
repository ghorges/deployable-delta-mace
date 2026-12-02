#!/usr/bin/env python3
"""Compare FusedDeltaMACECalculator against NaiveDeltaMACECalculator on unseen conformers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> int:
    from delta_mace import FusedDeltaMACECalculator, NaiveDeltaMACECalculator

    parser = argparse.ArgumentParser()
    parser.add_argument("--dft-model", type=Path, default=REPO_ROOT / "checkpoints" / "dft_base_128L1_swa20.model")
    parser.add_argument("--delta-model", type=Path, default=REPO_ROOT / "checkpoints" / "delta_head_64L0_scalar.model")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = parser.parse_args()

    confs = json.loads((REPO_ROOT / "benchmarks" / "ccsd_t_cc_pvtz_forces.json").read_text(encoding="utf-8"))
    sample = confs[-1]
    atoms = Atoms(numbers=sample["numbers"], positions=np.asarray(sample["positions_A"], dtype=np.float64))

    fused = FusedDeltaMACECalculator(args.dft_model, args.delta_model, device=args.device, default_dtype="float64")
    naive = NaiveDeltaMACECalculator(args.dft_model, args.delta_model, device=args.device, default_dtype="float64")

    at_f = atoms.copy()
    at_f.calc = fused
    e_fused = float(at_f.get_potential_energy())
    f_fused = np.asarray(at_f.get_forces(), dtype=np.float64)

    at_n = atoms.copy()
    at_n.calc = naive
    e_naive = float(at_n.get_potential_energy())
    f_naive = np.asarray(at_n.get_forces(), dtype=np.float64)

    de = abs(e_fused - e_naive)
    df_max = float(np.max(np.abs(f_fused - f_naive)))
    if de > 1e-11 or df_max > 1e-11:
        raise RuntimeError(f"Calculator mismatch: dE={de:.3e}, max_dF={df_max:.3e}")

    f_cc = np.asarray(sample["f_ccsd_t_cc_pvtz_eV_A"], dtype=np.float64)
    f_dft = np.asarray(sample["f_wb97x_631gs_eV_A"], dtype=np.float64)
    out = {
        "formula": sample["formula"],
        "conformer_rank": sample["conformer_rank"],
        "num_atoms": len(atoms),
        "energy_eV": e_fused,
        "abs_energy_diff_vs_naive_eV": de,
        "max_force_diff_vs_naive_eV_per_A": df_max,
        "raw_wb97x_force_mae_eV_per_A": float(np.mean(np.abs(f_dft - f_cc))),
        "asym_deployable_force_mae_eV_per_A": float(np.mean(np.abs(f_fused - f_cc))),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
