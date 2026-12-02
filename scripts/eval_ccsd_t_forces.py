#!/usr/bin/env python3
"""Evaluate nuclear force errors on the 15-conformer analytical CCSD(T)/cc-pVTZ benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
HA_BOHR_TO_EV_ANG = HA_TO_EV / BOHR_TO_ANG


def compute_pyscf_ccsd_t_forces(numbers: list[int], positions_A: np.ndarray) -> np.ndarray:
    from pyscf import cc, gto, scf
    from pyscf.grad import ccsd_t as ccsd_t_grad

    symbols = {1: "H", 6: "C", 7: "N", 8: "O"}
    atom_spec = [(symbols[int(z)], tuple(float(c) for c in positions_A[i])) for i, z in enumerate(numbers)]
    mol = gto.M(atom=atom_spec, basis="cc-pvtz", unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).set(conv_tol=1e-10).run()
    mycc = cc.CCSD(mf).set(conv_tol=1e-9, conv_tol_normt=1e-7).run()
    grad_ha_bohr = np.asarray(ccsd_t_grad.Gradients(mycc).kernel(), dtype=np.float64)
    return -grad_ha_bohr * HA_BOHR_TO_EV_ANG


def evaluate_calculator(confs: list[dict], calc) -> dict[str, float]:
    errs = []
    for entry in confs:
        at = Atoms(numbers=entry["numbers"], positions=np.asarray(entry["positions_A"], dtype=np.float64))
        at.calc = calc
        f_pred = np.asarray(at.get_forces(), dtype=np.float64)
        f_ref = np.asarray(entry["f_ccsd_t_cc_pvtz_eV_A"], dtype=np.float64)
        errs.append((f_pred - f_ref).ravel())
    diff = np.concatenate(errs)
    return {
        "n_conformers": len(confs),
        "n_force_components": int(diff.size),
        "force_mae_eV_per_A": float(np.mean(np.abs(diff))),
        "force_rmse_eV_per_A": float(np.sqrt(np.mean(diff ** 2))),
    }


def main() -> int:
    from delta_mace import FusedDeltaMACECalculator

    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=REPO_ROOT / "benchmarks" / "ccsd_t_cc_pvtz_forces.json")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--recompute-pyscf", action="store_true")
    args = parser.parse_args()

    confs = json.loads(args.benchmark.read_text(encoding="utf-8"))
    if args.recompute_pyscf:
        c0 = confs[0]
        f_recomp = compute_pyscf_ccsd_t_forces(c0["numbers"], np.asarray(c0["positions_A"], dtype=np.float64))
        max_dev = float(np.max(np.abs(f_recomp - np.asarray(c0["f_ccsd_t_cc_pvtz_eV_A"]))))
        print(json.dumps({"pyscf_recompute_check": c0["formula"], "max_abs_diff_eV_per_A": max_dev}))

    qm_diffs = np.concatenate([
        (np.asarray(c["f_wb97x_631gs_eV_A"]) - np.asarray(c["f_ccsd_t_cc_pvtz_eV_A"])).ravel() for c in confs
    ])
    report: dict[str, dict] = {
        "Raw_QM_wB97X_631Gs": {
            "n_conformers": len(confs),
            "n_force_components": int(qm_diffs.size),
            "force_mae_eV_per_A": float(np.mean(np.abs(qm_diffs))),
            "force_rmse_eV_per_A": float(np.sqrt(np.mean(qm_diffs ** 2))),
        }
    }

    ckpt_dir = REPO_ROOT / "checkpoints"
    routes = [
        ("Asym_Deployable_Delta_128L1_64L0", ckpt_dir / "dft_base_128L1_swa20.model", ckpt_dir / "delta_head_64L0_scalar.model"),
        ("Sym_Deployable_Delta_128L1_128L1", ckpt_dir / "dft_base_128L1_swa20.model", ckpt_dir / "delta_head_128L1_equiv.model"),
        ("Upgraded_Deployable_Delta_DFT200_Delta20", ckpt_dir / "dft_base_128L1_swa200.model", ckpt_dir / "delta_head_128L1_comp20.model"),
    ]
    for name, dft_p, del_p in routes:
        if dft_p.exists() and del_p.exists():
            calc = FusedDeltaMACECalculator(dft_p, del_p, device=args.device, default_dtype="float64")
            report[name] = evaluate_calculator(confs, calc)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
