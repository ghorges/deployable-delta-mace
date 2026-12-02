"""Integration test verifying FusedDeltaMACECalculator vs NaiveDeltaMACECalculator
on CPU in double precision (FP64) when checkpoints and mace-torch are installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fused_matches_naive_dual_calculator_to_machine_epsilon():
    pytest.importorskip("torch")
    pytest.importorskip("mace")
    from delta_mace import FusedDeltaMACECalculator, NaiveDeltaMACECalculator

    dft_ckpt = REPO_ROOT / "checkpoints" / "dft_base_128L1_swa20.model"
    del_ckpt = REPO_ROOT / "checkpoints" / "delta_head_64L0_scalar.model"
    bench_p = REPO_ROOT / "benchmarks" / "ccsd_t_cc_pvtz_forces.json"
    if not (dft_ckpt.exists() and del_ckpt.exists() and bench_p.exists()):
        pytest.skip("Checkpoints or force benchmark file not present.")

    confs = json.loads(bench_p.read_text(encoding="utf-8"))[:3]
    fused = FusedDeltaMACECalculator(dft_ckpt, del_ckpt, device="cpu", default_dtype="float64")
    naive = NaiveDeltaMACECalculator(dft_ckpt, del_ckpt, device="cpu", default_dtype="float64")

    atoms_list = [
        Atoms(numbers=c["numbers"], positions=np.asarray(c["positions_A"], dtype=np.float64))
        for c in confs
    ]
    for at in atoms_list:
        a1 = at.copy()
        a1.calc = fused
        a2 = at.copy()
        a2.calc = naive
        assert abs(a1.get_potential_energy() - a2.get_potential_energy()) < 1e-12
        assert float(np.max(np.abs(a1.get_forces() - a2.get_forces()))) < 1e-12

    batch_out = fused.predict_batch(atoms_list, batch_size=2, compute_forces=True)
    for idx, at in enumerate(atoms_list):
        a1 = at.copy()
        a1.calc = fused
        assert abs(float(batch_out["energy"][idx]) - a1.get_potential_energy()) < 1e-12
        assert float(np.max(np.abs(batch_out["forces"][idx] - a1.get_forces()))) < 1e-12
