"""Unit tests for hexadecimal graph_id sanitization and zero-leakage split assignment."""

from __future__ import annotations

import pytest

from delta_mace.data import assign_disjoint_graph_splits
from delta_mace.metrics import normalize_graph_id


def test_hexadecimal_graph_id_preserved_and_float_inf_rejected():
    # "215e300" looks like scientific notation > 1e308; as str it must be preserved intact
    assert normalize_graph_id("215e300") == "215e300"
    with pytest.raises(ValueError):
        normalize_graph_id(float("inf"))
    with pytest.raises(ValueError):
        normalize_graph_id("inf")


def test_zero_leakage_graph_partitioning():
    rows = [{"graph_id": f"g_{g:03d}", "conf": c} for g in range(50) for c in range((g % 5) + 1)]
    assign_disjoint_graph_splits(rows, seed=20260828)
    by_split = {"train": set(), "valid": set(), "test": set()}
    for r in rows:
        by_split[r["split"]].add(r["graph_id"])
    assert len(by_split["train"] & by_split["valid"]) == 0
    assert len(by_split["train"] & by_split["test"]) == 0
    assert len(by_split["valid"] & by_split["test"]) == 0
