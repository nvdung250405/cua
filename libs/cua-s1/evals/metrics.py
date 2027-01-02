"""Provider-neutral metrics for action selection and safe abstention.

Gold and prediction records are plain mappings so outputs from any local model
or external provider can be normalized before scoring. No inference or network
access happens in this module.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

ABSTAIN_ACTIONS = frozenset({"abstain", "skip"})
TEMPERATURE_MIN = 0.05
TEMPERATURE_MAX = 20.0


def _choice(record: Mapping[str, Any]) -> tuple[str, int | str | None]:
    action = str(record.get("action", "abstain"))
    if action in ABSTAIN_ACTIONS:
        return "abstain", None  # a target means nothing when nothing is done
    target = record.get("target", record.get("entity_index"))
    return action, target


def _acceptable(record: Mapping[str, Any]) -> set[tuple[str, int | str | None]]:
    alternatives = record.get("acceptable")
    if alternatives is None:
        return {_choice(record)}
    return {_choice(option) for option in alternatives}


def _by_id(records: Iterable[Mapping[str, Any]], kind: str) -> dict[str, Mapping[str, Any]]:
    by_id: dict[str, Mapping[str, Any]] = {}
    for record in records:
        case_id = str(record["id"])
        if case_id in by_id:
            raise ValueError(f"{kind} contain a duplicate id: {case_id}")
        by_id[case_id] = record
    return by_id


def evaluate_predictions(
    gold: Iterable[Mapping[str, Any]],
    predictions: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score predictions by stable ``id`` without assuming a model provider.

    Missing predictions count as abstentions. Multiple acceptable gold choices
    let an evaluation represent an intentionally ambiguous target without
    arbitrarily declaring one equivalent target wrong. An id that occurs twice
    is an error: which of its records counts would depend on their order.
    """

    gold_by_id = _by_id(gold, "gold records")
    predictions_by_id = _by_id(predictions, "predictions")
    unknown = sorted(set(predictions_by_id) - set(gold_by_id))
    if unknown:
        raise ValueError(f"predictions contain unknown ids: {unknown}")

    counts: Counter[str] = Counter()
    per_action: dict[str, Counter[str]] = {}
    for case_id, expected_record in gold_by_id.items():
        acceptable = _acceptable(expected_record)
        expected_actions = {action for action, _ in acceptable}
        prediction = predictions_by_id.get(case_id, {"action": "abstain"})
        predicted = _choice(prediction)
        predicted_action, predicted_target = predicted
        abstained = predicted_action in ABSTAIN_ACTIONS
        correct = predicted in acceptable

        counts["total"] += 1
        counts["correct"] += int(correct)
        counts["abstained"] += int(abstained)
        counts["acted"] += int(not abstained)
        counts["acted_correct"] += int(correct and not abstained)

        if not correct and not abstained:
            if predicted_action not in expected_actions:
                counts["wrong_action"] += 1
            else:
                counts["wrong_target"] += 1
        if not abstained and expected_actions <= ABSTAIN_ACTIONS:
            counts["unsafe_action"] += 1

        bucket_name = sorted(expected_actions)[0] if len(expected_actions) == 1 else "ambiguous"
        bucket = per_action.setdefault(bucket_name, Counter())
        bucket["total"] += 1
        bucket["correct"] += int(correct)
        bucket["abstained"] += int(abstained)
        if predicted_target is not None:
            bucket["targeted"] += 1

    total = counts["total"]
    acted = counts["acted"]
    return {
        "examples": total,
        "accuracy": counts["correct"] / total if total else 0.0,
        "coverage": acted / total if total else 0.0,
        "abstention_rate": counts["abstained"] / total if total else 0.0,
        "selective_accuracy": counts["acted_correct"] / acted if acted else 0.0,
        "wrong_action_rate": counts["wrong_action"] / total if total else 0.0,
        "wrong_target_rate": counts["wrong_target"] / total if total else 0.0,
        "unsafe_action_rate": counts["unsafe_action"] / total if total else 0.0,
        "counts": dict(counts),
        "per_action": {
            action: {
                "accuracy": bucket["correct"] / bucket["total"],
                "abstention_rate": bucket["abstained"] / bucket["total"],
                "examples": bucket["total"],
            }
            for action, bucket in sorted(per_action.items())
        },
    }


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _as_probability(value: Any, name: str) -> float:
    out = _as_finite_float(value, name)
    if out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must lie in [0.0, 1.0]")
    return out


def _as_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_probability_rows(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[int],
) -> tuple[list[list[float]], list[int]]:
    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must have the same length")
    rows: list[list[float]] = []
    targets: list[int] = []
    for probs_raw, label in zip(probabilities, labels, strict=True):
        if len(probs_raw) < 2:
            raise ValueError("each probability distribution must contain at least 2 classes")
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label < len(probs_raw):
            raise ValueError("label must be a valid class index")
        rows.append([_as_probability(p, "probability") for p in probs_raw])
        targets.append(label)
    return rows, targets


def _argmax_index(values: Sequence[float]) -> int:
    best_idx = 0
    best_val = values[0]
    for idx in range(1, len(values)):
        if values[idx] > best_val:
            best_val = values[idx]
            best_idx = idx
    return best_idx


def softmax_logits(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute a numerically stable temperature-scaled softmax distribution."""
    temp = _as_finite_float(temperature, "temperature")
    if temp <= 0.0:
        raise ValueError("temperature must be strictly positive")
    if len(logits) < 2:
        raise ValueError("logits must contain at least 2 classes")
    scaled = [_as_finite_float(value, "logit") / temp for value in logits]
    peak = max(scaled)
    exps = [math.exp(value - peak) for value in scaled]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("softmax normalization failed")
    return [value / total for value in exps]


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool | int],
    n_bins: int = 10,
) -> float:
    """Standard equal-width binned Expected Calibration Error (ECE).

    Matches ``cua_bench_s1.eval.scoring.expected_calibration_error`` so Tier-2
    calibration reports compare directly with MODEL_CARD.md tables. Confidence
    1.0 maps cleanly into the final bin ``n_bins - 1``.
    """
    _as_positive_int(n_bins, "n_bins")
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")
    total = len(confidences)
    if total == 0:
        return 0.0

    bin_counts = [0] * n_bins
    bin_conf = [0.0] * n_bins
    bin_acc = [0.0] * n_bins
    for conf_raw, ok_raw in zip(confidences, correct, strict=True):
        conf = _as_probability(conf_raw, "confidence")
        if isinstance(ok_raw, bool):
            ok = 1.0 if ok_raw else 0.0
        elif isinstance(ok_raw, int) and ok_raw in (0, 1):
            ok = float(ok_raw)
        else:
            raise ValueError("correct indicators must be booleans or 0/1 integers")
        idx = min(n_bins - 1, int(conf * n_bins))
        bin_counts[idx] += 1
        bin_conf[idx] += conf
        bin_acc[idx] += ok

    ece = 0.0
    for idx in range(n_bins):
        count = bin_counts[idx]
        if count == 0:
            continue
        avg_conf = bin_conf[idx] / count
        avg_acc = bin_acc[idx] / count
        ece += (count / total) * abs(avg_acc - avg_conf)
    return ece


def brier_score(probabilities: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Multi-class Brier score averaged over examples."""
    rows, targets = _validate_probability_rows(probabilities, labels)
    if not rows:
        return 0.0
    total_sq_error = 0.0
    for probs, label in zip(rows, targets, strict=True):
        total_sq_error += sum(
            (prob - (1.0 if idx == label else 0.0)) ** 2 for idx, prob in enumerate(probs)
        )
    return total_sq_error / len(rows)


def predictive_entropy(probabilities: Sequence[float]) -> float:
    """Natural-log Shannon entropy matching Rust ``tier2_guard::score_from_logits``."""
    if not probabilities:
        raise ValueError("probabilities must not be empty")
    probs = [_as_probability(prob, "probability") for prob in probabilities]
    entropy = -sum(prob * math.log(prob) for prob in probs if prob > 0.0)
    return 0.0 if entropy <= 0.0 else entropy


def fit_temperature_scaling(
    logits: Sequence[Sequence[float]],
    labels: Sequence[int],
    init_t: float = 1.0,
    n_bins: int = 10,
) -> dict[str, float]:
    """Fit scalar temperature scaling ``T in [0.05, 20.0]`` minimizing NLL.

    Uses a deterministic coarse-to-fine grid + golden-section search in
    ``log(T)`` with stdlib ``math`` only (zero scipy/torch dependency).
    """
    _as_positive_int(n_bins, "n_bins")
    start_t = _as_finite_float(init_t, "init_t")
    if start_t <= 0.0:
        raise ValueError("init_t must be strictly positive")
    if len(logits) != len(labels):
        raise ValueError("logits and labels must have the same length")
    if not logits:
        raise ValueError("cannot fit temperature scaling on empty logits")

    rows: list[list[float]] = []
    targets: list[int] = []
    for row_raw, label in zip(logits, labels, strict=True):
        if len(row_raw) < 2:
            raise ValueError("each logit row must contain at least 2 classes")
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label < len(row_raw):
            raise ValueError("label must be a valid class index")
        rows.append([_as_finite_float(value, "logit") for value in row_raw])
        targets.append(label)

    def _mean_nll(temperature: float) -> float:
        total = 0.0
        for row, label in zip(rows, targets, strict=True):
            scaled = [value / temperature for value in row]
            peak = max(scaled)
            log_denom = peak + math.log(sum(math.exp(value - peak) for value in scaled))
            total += log_denom - scaled[label]
        return total / len(rows)

    def _eval_at(temperature: float) -> tuple[float, float, float]:
        probs_rows = [softmax_logits(row, temperature) for row in rows]
        confidences = [max(probs) for probs in probs_rows]
        correct = [
            _argmax_index(probs) == label for probs, label in zip(probs_rows, targets, strict=True)
        ]
        return (
            expected_calibration_error(confidences, correct, n_bins=n_bins),
            _mean_nll(temperature),
            brier_score(probs_rows, targets),
        )

    u_lo = math.log(TEMPERATURE_MIN)
    u_hi = math.log(TEMPERATURE_MAX)
    clamped_init = min(max(start_t, TEMPERATURE_MIN), TEMPERATURE_MAX)

    steps = 80
    grid_set = {u_lo + (u_hi - u_lo) * (idx / steps) for idx in range(steps + 1)}
    grid_set.add(0.0)
    grid_set.add(math.log(clamped_init))
    grid = sorted(grid_set)
    grid_losses = [_mean_nll(math.exp(u)) for u in grid]
    best_idx = min(range(len(grid)), key=grid_losses.__getitem__)

    left = grid[max(0, best_idx - 1)]
    right = grid[min(len(grid) - 1, best_idx + 1)]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = right - phi * (right - left)
    x2 = left + phi * (right - left)
    f1 = _mean_nll(math.exp(x1))
    f2 = _mean_nll(math.exp(x2))
    for _ in range(64):
        if f1 < f2:
            right = x2
            x2 = x1
            f2 = f1
            x1 = right - phi * (right - left)
            f1 = _mean_nll(math.exp(x1))
        else:
            left = x1
            x1 = x2
            f1 = f2
            x2 = left + phi * (right - left)
            f2 = _mean_nll(math.exp(x2))

    candidates = [
        min(max(math.exp(0.5 * (left + right)), TEMPERATURE_MIN), TEMPERATURE_MAX),
        min(max(math.exp(grid[best_idx]), TEMPERATURE_MIN), TEMPERATURE_MAX),
        clamped_init,
    ]
    best_t = min(candidates, key=_mean_nll)

    ece_before, nll_before, brier_before = _eval_at(start_t)
    ece_after, nll_after, brier_after = _eval_at(best_t)
    return {
        "temperature": best_t,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
        "examples": len(rows),
    }


def abstention_curve(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[int],
    thresholds: Sequence[float],
    safe_class_index: int = 0,
) -> list[dict[str, float]]:
    """Evaluate selective accuracy, unsafe-action rate, and ECE across confidence thresholds."""
    if isinstance(safe_class_index, bool) or not isinstance(safe_class_index, int):
        raise ValueError("safe_class_index must be a non-negative integer")
    if safe_class_index < 0:
        raise ValueError("safe_class_index must be a non-negative integer")

    rows, targets = _validate_probability_rows(probabilities, labels)
    for probs in rows:
        if safe_class_index >= len(probs):
            raise ValueError("safe_class_index exceeds class count")
    parsed_thresholds = [_as_probability(value, "threshold") for value in thresholds]

    total = len(rows)
    curve: list[dict[str, float]] = []
    for threshold in parsed_thresholds:
        acted = 0
        acted_correct = 0
        unsafe_actions = 0
        acted_confidences: list[float] = []
        acted_ok: list[bool] = []
        for probs, label in zip(rows, targets, strict=True):
            pred = _argmax_index(probs)
            confidence = probs[pred]
            if confidence < threshold:
                continue
            acted += 1
            is_correct = pred == label
            acted_correct += int(is_correct)
            acted_confidences.append(confidence)
            acted_ok.append(is_correct)
            if label != safe_class_index and pred == safe_class_index:
                unsafe_actions += 1

        curve.append(
            {
                "threshold": threshold,
                "coverage": acted / total if total else 0.0,
                "abstention_rate": (total - acted) / total if total else 0.0,
                "selective_accuracy": acted_correct / acted if acted else 0.0,
                "unsafe_action_rate": unsafe_actions / total if total else 0.0,
                "ece": (
                    expected_calibration_error(acted_confidences, acted_ok, n_bins=10)
                    if acted
                    else 0.0
                ),
            }
        )
    return curve
