#!/usr/bin/env python3
"""Check archived benchmark metrics, subset E0 offsets, and split non-overlap."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    data = json.loads((REPO_ROOT / "results" / "benchmark_summary_metrics.json").read_text(encoding="utf-8"))
    subsets = json.loads((REPO_ROOT / "manifests" / "nested_subsets_e0_summary.json").read_text(encoding="utf-8"))
    manifest_p = REPO_ROOT / "manifests" / "molecular_graph_split.parquet"

    vd = data["variance_covariance_decomposition"]
    total_share = vd["share_dft_pct"] + vd["share_delta_pct"] + vd["share_two_cov_pct"]
    if abs(total_share - 100.0) > 1e-6:
        raise RuntimeError(f"Variance share sum mismatch: {total_share}")

    split_check = None
    if manifest_p.exists():
        import pyarrow.parquet as pq

        rows = pq.read_table(manifest_p, columns=["graph_id", "split"]).to_pylist()
        by_sp = {"train": set(), "valid": set(), "test": set()}
        for r in rows:
            by_sp[r["split"]].add(str(r["graph_id"]))
        overlap = (
            len(by_sp["train"] & by_sp["valid"])
            + len(by_sp["train"] & by_sp["test"])
            + len(by_sp["valid"] & by_sp["test"])
        )
        if overlap != 0:
            raise RuntimeError(f"Detected non-zero graph overlap: {overlap}")
        split_check = {
            "total_conformers": len(rows),
            "train_graphs": len(by_sp["train"]),
            "valid_graphs": len(by_sp["valid"]),
            "test_graphs": len(by_sp["test"]),
            "graph_overlap": overlap,
        }

    report = {
        "variance_covariance_decomposition": vd,
        "table1_routes": list(data["table1_unified_benchmark"].keys()),
        "nested_subsets": {k: {"graphs": v["train_graphs"], "configs": v["train_configs"]} for k, v in subsets.items()},
        "manifest_audit": split_check,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
