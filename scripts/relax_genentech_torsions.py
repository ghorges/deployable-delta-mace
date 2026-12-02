#!/usr/bin/env python3
"""Score single-point and constrained dihedral FIRE relaxations on Genentech torsion scans."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from ase import Atoms
from ase.constraints import FixInternals
from ase.io import write
from ase.optimize import FIRE

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def circular_error_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def main() -> int:
    from rdkit import Chem
    from delta_mace import EV_TO_KCAL_MOL, FusedDeltaMACECalculator, score_torsion_scan_profiles

    parser = argparse.ArgumentParser()
    parser.add_argument("--sdf", type=Path, required=True, help="Path to Genentech torsion benchmark SDF")
    parser.add_argument("--dft-model", type=Path, required=True)
    parser.add_argument("--delta-model", type=Path)
    parser.add_argument("--relax", action="store_true")
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-xyz", type=Path)
    args = parser.parse_args()

    if args.delta_model:
        calc = FusedDeltaMACECalculator(args.dft_model, args.delta_model, device=args.device, default_dtype="float64")
    else:
        import torch
        from mace.calculators import MACECalculator

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        calc = MACECalculator(model_paths=str(args.dft_model.resolve()), device=dev, default_dtype="float64")

    profiles_kcal: dict[str, list[tuple[float, float]]] = defaultdict(list)
    out_atoms: list[Atoms] = []
    n_conv = 0
    max_angle_err = 0.0

    with args.sdf.open("rb") as fh:
        supplier = Chem.ForwardSDMolSupplier(fh, removeHs=False)
        for mol in supplier:
            if mol is None or mol.GetProp("MinMethod") != "CCSD_T_CBS_MP2":
                continue
            if not {a.GetSymbol() for a in mol.GetAtoms()} <= {"H", "C", "N", "O"}:
                continue

            prof = str(mol.GetProp("Number"))
            conf = mol.GetConformer()
            atoms = Atoms(
                numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
                positions=[list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())],
            )
            indices = [int(x) for x in mol.GetProp("ScanAtoms_1").split()]
            target_deg = float(mol.GetProp("ScanVar_1"))
            ref_kcal = float(mol.GetProp("deltaE"))

            atoms.calc = calc
            if args.relax:
                atoms.set_constraint(FixInternals(dihedrals_deg=[[target_deg, indices]]))
                opt = FIRE(atoms, logfile=None, maxstep=0.1)
                conv = bool(opt.run(fmax=args.fmax, steps=args.max_steps))
                n_conv += int(conv)
                fin_deg = float(atoms.get_dihedral(*indices))
                max_angle_err = max(max_angle_err, circular_error_deg(fin_deg, target_deg))
            pred_kcal = float(atoms.get_potential_energy()) * EV_TO_KCAL_MOL
            profiles_kcal[prof].append((ref_kcal, pred_kcal))

            atoms.calc = None
            atoms.info["source_group"] = prof
            atoms.info["torsion_angle_deg"] = target_deg
            atoms.info["predicted_energy_kcal_mol"] = pred_kcal
            out_atoms.append(atoms)

    summary = score_torsion_scan_profiles(profiles_kcal)
    summary["mode"] = "FixInternals_FIRE_relaxed" if args.relax else "MP2_single_point"
    summary["total_conformers"] = len(out_atoms)
    if args.relax:
        summary["converged_conformers"] = n_conv
        summary["max_dihedral_deviation_deg"] = max_angle_err

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.output_xyz:
        args.output_xyz.parent.mkdir(parents=True, exist_ok=True)
        write(args.output_xyz, out_atoms, format="extxyz")

    print(json.dumps({k: v for k, v in summary.items() if k != "per_profile"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
