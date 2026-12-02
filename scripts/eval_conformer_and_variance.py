#!/usr/bin/env python3
"""Evaluate unseen-graph conformer energetics and centered error variance decomposition."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import iread

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> int:
    import pyarrow.parquet as pq
    from delta_mace import (
        FusedDeltaMACECalculator,
        centered_variance_decomposition,
        evaluate_conformer_predictions,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--cc-test-xyz", type=Path, required=True)
    parser.add_argument("--dft-test-xyz", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "manifests" / "molecular_graph_split.parquet")
    parser.add_argument("--dft-model", type=Path, default=REPO_ROOT / "checkpoints" / "dft_base_128L1_swa20.model")
    parser.add_argument("--delta-model", type=Path, default=REPO_ROOT / "checkpoints" / "delta_head_128L1_equiv.model")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    test_rows = [r for r in pq.read_table(args.manifest).to_pylist() if r["split"] == "test"]
    graph_ids = [str(r["graph_id"]) for r in test_rows]

    cc_atoms = list(iread(args.cc_test_xyz, index=":"))
    dft_atoms = list(iread(args.dft_test_xyz, index=":"))
    if not (len(cc_atoms) == len(dft_atoms) == len(graph_ids)):
        raise ValueError("Test XYZ length does not match test manifest.")

    e_cc_ref = np.array([float(a.info["REF_energy"]) for a in cc_atoms], dtype=np.float64)
    e_dft_ref = np.array([float(a.info["REF_energy"]) for a in dft_atoms], dtype=np.float64)
    n_atoms = np.array([len(a) for a in cc_atoms], dtype=int)

    calc = FusedDeltaMACECalculator(args.dft_model, args.delta_model, device=args.device, default_dtype="float64")
    preds = calc.predict_batch(cc_atoms, batch_size=args.batch_size, compute_forces=False)

    out = {
        "deployable_dual_surrogate": evaluate_conformer_predictions(
            e_cc_ref, preds["energy"], n_atoms, graph_ids, e_dft_ref_eV=e_dft_ref
        ),
        "oracle_qm_dft_plus_delta": evaluate_conformer_predictions(
            e_cc_ref, e_dft_ref + preds["energy_delta"], n_atoms, graph_ids, e_dft_ref_eV=e_dft_ref
        ),
        "centered_variance_covariance_decomposition": centered_variance_decomposition(
            e_cc_ref, e_dft_ref, preds["energy_dft"], preds["energy_delta"], graph_ids
        ),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
