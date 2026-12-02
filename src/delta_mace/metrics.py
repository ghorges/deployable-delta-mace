"""Molecule-centered conformational variance decomposition and evaluation metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

KCAL_MOL_TO_EV = 0.0433641153087705
EV_TO_KCAL_MOL = 1.0 / KCAL_MOL_TO_EV


def normalize_graph_id(raw_id: Any) -> str:
    """Keep graph identifiers as strings so hex hashes such as '215e300' are not parsed as inf."""
    if isinstance(raw_id, float) and not np.isfinite(raw_id):
        raise ValueError(f"Non-finite float graph_id ({raw_id!r}); read graph IDs as strings.")
    s = str(raw_id).strip()
    if not s or s.lower() in ("inf", "-inf", "nan"):
        raise ValueError(f"Invalid graph_id: {raw_id!r}")
    return s


def centered_variance_decomposition(
    e_cc_ref_eV: Sequence[float],
    e_dft_ref_eV: Sequence[float],
    pred_dft_eV: Sequence[float],
    pred_delta_eV: Sequence[float],
    graph_ids: Sequence[Any],
) -> dict[str, Any]:
    """Decompose multi-conformer MSE(e_deploy) into MSE(e_DFT) + MSE(e_Delta) + 2*Cov."""
    cc = np.asarray(e_cc_ref_eV, dtype=np.float64)
    dft = np.asarray(e_dft_ref_eV, dtype=np.float64)
    p_dft = np.asarray(pred_dft_eV, dtype=np.float64)
    p_del = np.asarray(pred_delta_eV, dtype=np.float64)
    if not (len(cc) == len(dft) == len(p_dft) == len(p_del) == len(graph_ids)):
        raise ValueError("Input arrays and graph_ids must have matching lengths.")

    delta_ref = cc - dft
    p_dep = p_dft + p_del

    by_graph: dict[str, list[int]] = defaultdict(list)
    for idx, gid in enumerate(graph_ids):
        by_graph[normalize_graph_id(gid)].append(idx)

    e_dft_cent: list[np.ndarray] = []
    e_del_cent: list[np.ndarray] = []
    e_dep_cent: list[np.ndarray] = []
    n_multi_graphs = 0

    for gid in sorted(by_graph.keys()):
        idxs = by_graph[gid]
        if len(idxs) < 2:
            continue
        n_multi_graphs += 1
        u = p_dft[idxs] - dft[idxs]
        v = p_del[idxs] - delta_ref[idxs]
        w = p_dep[idxs] - cc[idxs]
        e_dft_cent.append(u - u.mean())
        e_del_cent.append(v - v.mean())
        e_dep_cent.append(w - w.mean())

    if n_multi_graphs == 0:
        raise ValueError("No multi-conformer graphs (M_g >= 2) found.")

    edft_all = np.concatenate(e_dft_cent)
    edel_all = np.concatenate(e_del_cent)
    edep_all = np.concatenate(e_dep_cent)

    identity_max_err = float(np.max(np.abs(edep_all - (edft_all + edel_all))))
    mse_dft = float(np.mean(edft_all ** 2))
    mse_del = float(np.mean(edel_all ** 2))
    mse_dep = float(np.mean(edep_all ** 2))
    two_cov = float(2.0 * np.mean(edft_all * edel_all))

    r_val, p_pear = pearsonr(edft_all, edel_all)
    rho_val, p_spear = spearmanr(edft_all, edel_all)

    return {
        "n_multi_conformer_graphs": n_multi_graphs,
        "n_multi_conformers": int(len(edep_all)),
        "pointwise_identity_max_abs_error_eV": identity_max_err,
        "mse_deploy_eV2": mse_dep,
        "mse_dft_eV2": mse_dft,
        "mse_delta_eV2": mse_del,
        "two_cov_eV2": two_cov,
        "mse_decomposition_residual_eV2": abs(mse_dep - (mse_dft + mse_del + two_cov)),
        "rmse_deploy_meV": float(np.sqrt(mse_dep) * 1000.0),
        "rmse_dft_meV": float(np.sqrt(mse_dft) * 1000.0),
        "rmse_delta_meV": float(np.sqrt(mse_del) * 1000.0),
        "share_dft_pct": float(100.0 * mse_dft / mse_dep),
        "share_delta_pct": float(100.0 * mse_del / mse_dep),
        "share_two_cov_pct": float(100.0 * two_cov / mse_dep),
        "variance_ratio_dft_over_delta": float(mse_dft / max(mse_del, 1e-30)),
        "pearson_r": float(r_val),
        "pearson_p": float(p_pear),
        "spearman_rho": float(rho_val),
        "spearman_p": float(p_spear),
    }


def evaluate_conformer_predictions(
    e_cc_ref_eV: Sequence[float],
    pred_eV: Sequence[float],
    num_atoms: Sequence[int],
    graph_ids: Sequence[Any],
    *,
    e_dft_ref_eV: Sequence[float] | None = None,
    n_bootstrap: int = 5000,
    seed: int = 20260828,
) -> dict[str, Any]:
    """Compute total energy MAE, relative conformer MAE, and graph-cluster bootstrap CIs."""
    cc = np.asarray(e_cc_ref_eV, dtype=np.float64)
    pred = np.asarray(pred_eV, dtype=np.float64)
    nat = np.asarray(num_atoms, dtype=np.float64)
    dft = np.asarray(e_dft_ref_eV, dtype=np.float64) if e_dft_ref_eV is not None else None

    by_mol: dict[str, list[int]] = defaultdict(list)
    for idx, gid in enumerate(graph_ids):
        by_mol[normalize_graph_id(gid)].append(idx)

    mol_mae: list[float] = []
    mol_base_mae: list[float] = []
    mol_counts: list[int] = []

    for gid in sorted(by_mol.keys()):
        idxs = by_mol[gid]
        ref_rel = cc[idxs] - cc[idxs].min()
        pred_rel = pred[idxs] - pred[idxs].min()
        mol_mae.append(float(np.mean(np.abs(pred_rel - ref_rel))))
        mol_counts.append(len(idxs))
        if dft is not None:
            base_rel = dft[idxs] - dft[idxs].min()
            mol_base_mae.append(float(np.mean(np.abs(base_rel - ref_rel))))

    m_err = np.asarray(mol_mae, dtype=np.float64)
    m_cnt = np.asarray(mol_counts, dtype=np.float64)
    multi_mask = m_cnt >= 2

    cw_mae = float(np.sum(m_err * m_cnt) / np.sum(m_cnt))
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(m_err), size=(n_bootstrap, len(m_err)))
    w_b = m_cnt[boot_idx]
    cw_boot = np.sum(m_err[boot_idx] * w_b, axis=1) / np.sum(w_b, axis=1)
    cw_ci95 = [float(x) for x in np.quantile(cw_boot, [0.025, 0.975])]

    out: dict[str, Any] = {
        "n_configs": int(len(cc)),
        "n_graphs_all": int(len(m_err)),
        "n_graphs_multi_conformer": int(np.sum(multi_mask)),
        "total_energy_mae_eV": float(np.mean(np.abs(pred - cc))),
        "total_energy_mae_meV_per_atom": float(1000.0 * np.sum(np.abs(pred - cc)) / np.sum(nat)),
        "conformer_mae_config_weighted_meV": cw_mae * 1000.0,
        "conformer_mae_config_weighted_ci95_meV": [x * 1000.0 for x in cw_ci95],
        "conformer_mae_macro_all_meV": float(np.mean(m_err) * 1000.0),
        "conformer_mae_macro_multi_meV": float(np.mean(m_err[multi_mask]) * 1000.0) if np.any(multi_mask) else None,
    }
    if dft is not None:
        m_base = np.asarray(mol_base_mae, dtype=np.float64)
        cw_base = float(np.sum(m_base * m_cnt) / np.sum(m_cnt))
        out["raw_dft_conformer_mae_config_weighted_meV"] = cw_base * 1000.0
        out["improvement_vs_dft_pct"] = float(100.0 * (1.0 - cw_mae / cw_base))
    return out


def score_torsion_scan_profiles(
    profiles_ref_pred_kcal: dict[str, Sequence[tuple[float, float]]],
    *,
    n_bootstrap: int = 5000,
    seed: int = 20260828,
) -> dict[str, Any]:
    """Score 360-degree dihedral scan profiles in kcal/mol."""
    prof_maes: list[float] = []
    prof_rmses: list[float] = []
    barrier_errs: list[float] = []
    outlier_ids: list[str] = []
    per_profile: dict[str, dict[str, float]] = {}

    for pid in sorted(profiles_ref_pred_kcal.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
        arr = np.asarray(profiles_ref_pred_kcal[pid], dtype=np.float64)
        ref = arr[:, 0] - arr[:, 0].min()
        pred = arr[:, 1] - arr[:, 1].min()
        mae = float(np.mean(np.abs(pred - ref)))
        rmse = float(np.sqrt(np.mean((pred - ref) ** 2)))
        b_err = float(abs(np.ptp(pred) - np.ptp(ref)))
        prof_maes.append(mae)
        prof_rmses.append(rmse)
        barrier_errs.append(b_err)
        if mae > 1.0:
            outlier_ids.append(str(pid))
        per_profile[str(pid)] = {
            "profile_mae_kcal_mol": mae,
            "profile_rmse_kcal_mol": rmse,
            "barrier_abs_error_kcal_mol": b_err,
        }

    p_arr = np.asarray(prof_maes, dtype=np.float64)
    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, len(p_arr), size=(n_bootstrap, len(p_arr)))
    ci95 = [float(x) for x in np.quantile(np.mean(p_arr[b_idx], axis=1), [0.025, 0.975])]

    return {
        "n_profiles": int(len(p_arr)),
        "profile_mae_kcal_mol_macro": float(np.mean(p_arr)),
        "profile_mae_kcal_mol_median": float(np.median(p_arr)),
        "profile_mae_kcal_mol_ci95": ci95,
        "profile_rmse_kcal_mol_macro": float(np.mean(prof_rmses)),
        "barrier_height_mae_kcal_mol": float(np.mean(barrier_errs)),
        "profiles_over_1_kcal_mol": int(len(outlier_ids)),
        "outlier_profile_ids": outlier_ids,
        "per_profile": per_profile,
    }
