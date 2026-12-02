"""Unit tests for the exact molecule-centered variance-covariance decomposition
and stoichiometry offset invariance.
"""

from __future__ import annotations

import numpy as np

from delta_mace.metrics import centered_variance_decomposition, evaluate_conformer_predictions


def test_centered_variance_covariance_identity_and_e0_invariance():
    rng = np.random.default_rng(12345)
    graph_ids = ["g_alpha"] * 6 + ["g_beta"] * 5 + ["215e300"] * 4 + ["singleton"] * 1
    n = len(graph_ids)

    e_dft_ref = rng.normal(-2500.0, 2.0, size=n)
    delta_ref = rng.normal(-1.2, 0.15, size=n)
    e_cc_ref = e_dft_ref + delta_ref

    err_dft = rng.normal(0.0, 0.034, size=n)
    err_del = -0.15 * err_dft + rng.normal(0.0, 0.014, size=n)

    pred_dft = e_dft_ref + err_dft
    pred_del = delta_ref + err_del

    res = centered_variance_decomposition(e_cc_ref, e_dft_ref, pred_dft, pred_del, graph_ids)

    assert res["n_multi_conformer_graphs"] == 3
    assert res["n_multi_conformers"] == 15
    assert res["pointwise_identity_max_abs_error_eV"] < 1e-11
    assert res["mse_decomposition_residual_eV2"] < 1e-13
    assert abs((res["share_dft_pct"] + res["share_delta_pct"] + res["share_two_cov_pct"]) - 100.0) < 1e-9

    # Adding arbitrary per-molecule constant stoichiometry/E0 offsets must leave
    # all centered variance-covariance terms strictly invariant.
    offsets = np.array([12.5] * 6 + [-8.3] * 5 + [42.0] * 4 + [3.1] * 1)
    res_shifted = centered_variance_decomposition(
        e_cc_ref, e_dft_ref, pred_dft + offsets, pred_del - 0.3 * offsets, graph_ids
    )
    assert np.isclose(res["mse_deploy_eV2"], res_shifted["mse_deploy_eV2"], atol=1e-15)
    assert np.isclose(res["two_cov_eV2"], res_shifted["two_cov_eV2"], atol=1e-15)


def test_conformer_evaluation_metrics():
    graph_ids = ["mol1", "mol1", "mol2", "mol2", "mol2"]
    e_cc = np.array([0.0, 0.10, 0.0, 0.20, 0.40])
    pred = np.array([0.0, 0.12, 0.0, 0.19, 0.42])
    nat = [10, 10, 12, 12, 12]
    m = evaluate_conformer_predictions(e_cc, pred, nat, graph_ids, n_bootstrap=200)
    assert m["n_configs"] == 5
    assert m["n_graphs_all"] == 2
    assert m["n_graphs_multi_conformer"] == 2
    assert m["conformer_mae_config_weighted_meV"] > 0.0
