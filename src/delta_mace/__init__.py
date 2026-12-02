"""Deployable explicit dual-surrogate Delta-MACE force fields."""

from __future__ import annotations

from delta_mace.calculator import (
    FusedDeltaMACECalculator,
    NaiveDeltaMACECalculator,
    OracleDeltaCalculator,
)
from delta_mace.metrics import (
    EV_TO_KCAL_MOL,
    centered_variance_decomposition,
    evaluate_conformer_predictions,
    score_torsion_scan_profiles,
)

__all__ = [
    "EV_TO_KCAL_MOL",
    "FusedDeltaMACECalculator",
    "NaiveDeltaMACECalculator",
    "OracleDeltaCalculator",
    "centered_variance_decomposition",
    "evaluate_conformer_predictions",
    "score_torsion_scan_profiles",
]
__version__ = "1.0.0"
