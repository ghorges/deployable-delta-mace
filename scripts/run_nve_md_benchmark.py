#!/usr/bin/env python3
"""Microcanonical (NVE) Velocity-Verlet molecular dynamics conservation benchmark."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.io import iread
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.md.verlet import VelocityVerlet
from ase.optimize import FIRE

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def run_nve_trajectory(
    atoms_init: Atoms,
    calc,
    *,
    seed: int = 20260828,
    dt_fs: float = 0.5,
    n_steps: int = 2000,
    temperature_K: float = 300.0,
    sample_stride: int = 20,
) -> dict:
    at = atoms_init.copy()
    at.calc = calc
    t0 = time.perf_counter()

    opt = FIRE(at, logfile=None)
    opt_conv = bool(opt.run(fmax=0.02, steps=200))

    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(at, temperature_K=temperature_K, rng=rng)
    Stationary(at)
    ZeroRotation(at)

    dyn = VelocityVerlet(at, dt_fs * units.fs)
    n_atoms = len(at)
    e0_tot = float(at.get_potential_energy() + at.get_kinetic_energy())
    times_ps = [0.0]
    etot_trace = [e0_tot]

    pos0 = at.positions.copy()
    dmat0 = np.linalg.norm(pos0[:, None, :] - pos0[None, :, :], axis=-1)
    bi, bj = np.where((dmat0 > 0.4) & (dmat0 < 1.75) & (np.triu(np.ones_like(dmat0), 1) > 0))
    d_bonds0 = dmat0[bi, bj]
    max_bond_excursion_A = 0.0
    survived = True
    failure_reason = None

    for step in range(1, n_steps + 1):
        dyn.run(1)
        if step % sample_stride == 0:
            etot = float(at.get_potential_energy() + at.get_kinetic_energy())
            temp = float(at.get_temperature())
            if not np.isfinite(etot) or abs(etot - e0_tot) / n_atoms > 1.0 or temp > 5000.0:
                survived = False
                failure_reason = f"diverged_step_{step}"
                break
            if len(bi) > 0:
                cur_d = np.linalg.norm(at.positions[bi] - at.positions[bj], axis=-1)
                max_bond_excursion_A = max(max_bond_excursion_A, float(np.max(np.abs(cur_d - d_bonds0))))
                if np.max(cur_d) > 3.0 or np.min(cur_d) < 0.5:
                    survived = False
                    failure_reason = f"bond_rupture_step_{step}"
                    break
            times_ps.append(step * dt_fs / 1000.0)
            etot_trace.append(etot)

    t_arr = np.asarray(times_ps, dtype=np.float64)
    de_uev_atom = 1e6 * (np.asarray(etot_trace, dtype=np.float64) - e0_tot) / n_atoms
    slope_uev_atom_ps = float(np.polyfit(t_arr, de_uev_atom, 1)[0]) if len(t_arr) >= 3 else float("nan")

    return {
        "formula": at.get_chemical_formula(),
        "num_atoms": n_atoms,
        "survived": survived,
        "failure_reason": failure_reason,
        "opt_converged": opt_conv,
        "completed_ps": float(t_arr[-1]),
        "abs_drift_rate_ueV_per_atom_per_ps": abs(slope_uev_atom_ps),
        "max_bond_length_deviation_A": max_bond_excursion_A,
        "wall_time_sec": time.perf_counter() - t0,
    }


def main() -> int:
    from delta_mace import FusedDeltaMACECalculator

    parser = argparse.ArgumentParser()
    parser.add_argument("--xyz", type=Path, default=REPO_ROOT / "benchmarks" / "sample_druglike_conformers.xyz")
    parser.add_argument("--dft-model", type=Path, default=REPO_ROOT / "checkpoints" / "dft_base_128L1_swa20.model")
    parser.add_argument("--delta-model", type=Path, default=REPO_ROOT / "checkpoints" / "delta_head_64L0_scalar.model")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    calc = FusedDeltaMACECalculator(args.dft_model, args.delta_model, device=args.device, default_dtype="float64")
    records = []
    for idx, atoms in enumerate(iread(args.xyz, index=":")):
        res = run_nve_trajectory(atoms, calc, seed=20260828 + idx, dt_fs=args.dt_fs, n_steps=args.steps)
        records.append(res)
        print(json.dumps(res), flush=True)

    drifts = [r["abs_drift_rate_ueV_per_atom_per_ps"] for r in records if r["survived"]]
    summary = {
        "n_molecules": len(records),
        "survival_rate": sum(r["survived"] for r in records) / max(1, len(records)),
        "median_abs_drift_ueV_per_atom_per_ps": float(np.median(drifts)) if drifts else None,
        "trajectories": records,
    }
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
