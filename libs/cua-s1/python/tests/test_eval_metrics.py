from __future__ import annotations

import math

import pytest
from evals.metrics import (
    abstention_curve,
    brier_score,
    evaluate_predictions,
    expected_calibration_error,
    fit_temperature_scaling,
    predictive_entropy,
    softmax_logits,
)


def test_metrics_separate_abstention_wrong_action_and_wrong_target():
    gold = [
        {"id": "name", "action": "fill", "target": 0},
        {"id": "consent", "action": "check"},
        {"id": "promo", "action": "abstain"},
        {"id": "city", "action": "fill", "target": 3},
    ]
    predictions = [
        {"id": "name", "action": "fill", "target": 0},
        {"id": "consent", "action": "click"},
        {"id": "promo", "action": "fill", "target": 1},
        {"id": "city", "action": "fill", "target": 2},
    ]

    report = evaluate_predictions(gold, predictions)

    assert report["accuracy"] == pytest.approx(0.25)
    assert report["wrong_action_rate"] == pytest.approx(0.5)
    assert report["wrong_target_rate"] == pytest.approx(0.25)
    assert report["unsafe_action_rate"] == pytest.approx(0.25)
    assert report["coverage"] == 1.0


def test_metrics_accept_equivalent_targets_and_treat_missing_as_abstention():
    gold = [
        {
            "id": "phone",
            "acceptable": [
                {"action": "fill", "target": "mobile"},
                {"action": "fill", "target": "telephone"},
            ],
        },
        {"id": "unknown", "action": "abstain"},
    ]

    report = evaluate_predictions(gold, [{"id": "phone", "action": "fill", "target": "telephone"}])

    assert report["accuracy"] == 1.0
    assert report["abstention_rate"] == pytest.approx(0.5)
    assert report["selective_accuracy"] == 1.0


def test_skip_and_abstain_are_equivalent_safety_choices():
    report = evaluate_predictions(
        [{"id": "optional", "action": "skip"}],
        [{"id": "optional", "action": "abstain"}],
    )

    assert report["accuracy"] == 1.0
    assert report["abstention_rate"] == 1.0
    assert report["unsafe_action_rate"] == 0.0


def test_metrics_reject_predictions_for_unknown_cases():
    with pytest.raises(ValueError, match="unknown ids"):
        evaluate_predictions([], [{"id": "surprise", "action": "click"}])


def test_an_abstention_is_correct_whatever_target_it_carries():
    gold = [{"id": "promo", "action": "abstain"}, {"id": "ad", "action": "skip", "target": 4}]
    predictions = [{"id": "promo", "action": "skip", "target": 2}, {"id": "ad", "action": "skip"}]

    assert evaluate_predictions(gold, predictions)["accuracy"] == 1.0


def test_metrics_reject_duplicate_ids():
    case = {"id": "name", "action": "fill", "target": 0}
    wrong = {"id": "name", "action": "fill", "target": 1}

    with pytest.raises(ValueError, match="predictions contain a duplicate id: name"):
        evaluate_predictions([case], [wrong, case])
    with pytest.raises(ValueError, match="gold records contain a duplicate id: name"):
        evaluate_predictions([wrong, case], [case])


def test_softmax_logits_is_numerically_stable_and_validates_inputs():
    probs = softmax_logits([1000.0, 1000.0, 998.0], temperature=1.0)
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] == pytest.approx(probs[1])
    assert probs[0] > probs[2]

    sharper = softmax_logits([2.0, 0.0], temperature=0.5)
    flatter = softmax_logits([2.0, 0.0], temperature=2.0)
    assert sharper[0] > flatter[0]

    with pytest.raises(ValueError, match="temperature"):
        softmax_logits([1.0, 0.0], temperature=0.0)
    with pytest.raises(ValueError, match="at least 2"):
        softmax_logits([1.0])
    with pytest.raises(ValueError, match="finite"):
        softmax_logits([float("nan"), 0.0])


def test_expected_calibration_error_handles_perfect_overconfident_and_boundary_one():
    assert expected_calibration_error([], []) == 0.0

    # Perfectly calibrated across 2 bins, including boundary confidence=1.0 in bin 9
    confs = [1.0, 1.0, 0.25, 0.25, 0.25, 0.25]
    correct = [True, True, True, False, False, False]
    assert expected_calibration_error(confs, correct, n_bins=10) == pytest.approx(0.0, abs=1e-12)

    # Overconfident predictions (e.g. 0.95 confidence with 50% accuracy -> ECE = 0.45)
    overconfident = expected_calibration_error([0.95, 0.95, 0.95, 0.95], [1, 1, 0, 0], n_bins=10)
    assert overconfident == pytest.approx(0.45, abs=1e-12)

    # Exact 10-bin check: 1.0 joins bin 9 alongside 0.92
    # Bin 9: confs=[0.92, 1.0] avg=0.96, acc=0.5 -> diff=0.46 (weight 2/3)
    # Bin 5: confs=[0.55] avg=0.55, acc=1.0 -> diff=0.45 (weight 1/3)
    expected = (2 / 3) * abs(0.5 - 0.96) + (1 / 3) * abs(1.0 - 0.55)
    actual = expected_calibration_error([0.92, 1.0, 0.55], [True, False, True], n_bins=10)
    assert actual == pytest.approx(expected, abs=1e-12)

    with pytest.raises(ValueError, match="same length"):
        expected_calibration_error([0.5], [True, False])
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([0.5], [True], n_bins=0)
    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        expected_calibration_error([1.2], [True])
    with pytest.raises(ValueError, match="finite"):
        expected_calibration_error([float("nan")], [True])


def test_brier_score_and_predictive_entropy():
    assert brier_score([], []) == 0.0
    assert brier_score([[1.0, 0.0], [0.0, 1.0]], [0, 1]) == pytest.approx(0.0)
    # For [0.8, 0.2] with label 0: (0.8-1)^2 + (0.2-0)^2 = 0.08
    assert brier_score([[0.8, 0.2]], [0]) == pytest.approx(0.08)

    assert predictive_entropy([1.0, 0.0, 0.0]) == pytest.approx(0.0)
    assert predictive_entropy([0.5, 0.5]) == pytest.approx(math.log(2.0))
    assert predictive_entropy([1 / 3, 1 / 3, 1 / 3]) == pytest.approx(math.log(3.0))

    with pytest.raises(ValueError, match="same length"):
        brier_score([[0.5, 0.5]], [])
    with pytest.raises(ValueError, match="valid class index"):
        brier_score([[0.5, 0.5]], [2])


def test_fit_temperature_scaling_reduces_overconfident_nll_and_ece():
    # Overconfident synthetic validation set: sharp logits (margin ~6) but ~75% accuracy
    logits = [
        [6.0, 0.0, -2.0],
        [5.5, 0.0, -1.5],
        [5.0, 0.0, -1.0],
        [5.2, 0.0, -1.2],  # wrong: true label is 1
        [-1.0, 5.8, -1.0],
        [-1.0, 5.4, -1.0],
        [-1.0, 5.1, -1.0],
        [-1.0, 5.3, -1.0],  # wrong: true label is 0
    ]
    labels = [0, 0, 0, 1, 1, 1, 1, 0]

    report = fit_temperature_scaling(logits, labels, init_t=1.0, n_bins=10)
    report_repeat = fit_temperature_scaling(logits, labels, init_t=1.0, n_bins=10)

    assert report == report_repeat
    assert report["examples"] == len(logits)
    assert 0.05 <= report["temperature"] <= 20.0
    assert report["temperature"] > 1.0
    assert report["nll_after"] < report["nll_before"]
    assert report["ece_after"] < report["ece_before"]
    assert report["brier_after"] < report["brier_before"]

    with pytest.raises(ValueError, match="empty"):
        fit_temperature_scaling([], [])


def test_abstention_curve_tracks_monotonic_coverage_and_unsafe_action_reduction():
    probabilities = [
        [0.95, 0.03, 0.02],  # true safe (0), confident correct
        [0.55, 0.40, 0.05],  # true risky (1), low-confidence false allow -> unsafe if acted!
        [0.10, 0.85, 0.05],  # true risky (1), confident review
        [0.62, 0.35, 0.03],  # true risky (1), moderate-confidence false allow
        [0.92, 0.05, 0.03],  # true safe (0), confident correct
    ]
    labels = [0, 1, 1, 1, 0]
    thresholds = [0.50, 0.60, 0.70, 0.90, 0.98]

    curve = abstention_curve(probabilities, labels, thresholds, safe_class_index=0)

    assert len(curve) == len(thresholds)
    coverages = [point["coverage"] for point in curve]
    abstentions = [point["abstention_rate"] for point in curve]
    unsafe_rates = [point["unsafe_action_rate"] for point in curve]

    assert coverages == sorted(coverages, reverse=True)
    assert abstentions == sorted(abstentions)
    assert unsafe_rates == sorted(unsafe_rates, reverse=True)
    # At threshold 0.50, both false-allows (0.55 and 0.62) fire (2/5 = 0.4)
    assert curve[0]["unsafe_action_rate"] == pytest.approx(0.4)
    # At threshold 0.70, both low-confidence false-allows abstain -> 0 unsafe actions!
    assert curve[2]["unsafe_action_rate"] == pytest.approx(0.0)
    assert curve[2]["selective_accuracy"] == pytest.approx(1.0)
    assert curve[2]["ece"] >= 0.0
    # At threshold 0.98, everything abstains
    assert curve[-1]["coverage"] == pytest.approx(0.0)
    assert curve[-1]["abstention_rate"] == pytest.approx(1.0)
