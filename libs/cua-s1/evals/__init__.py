"""Offline evaluation helpers for Cua-S1 predictions and Tier-2 calibration."""

from .metrics import (
    abstention_curve,
    brier_score,
    evaluate_predictions,
    expected_calibration_error,
    fit_temperature_scaling,
    predictive_entropy,
    softmax_logits,
)

__all__ = [
    "abstention_curve",
    "brier_score",
    "evaluate_predictions",
    "expected_calibration_error",
    "fit_temperature_scaling",
    "predictive_entropy",
    "softmax_logits",
]
