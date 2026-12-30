#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-MIT
# Copyright (c) 2026 Cua AI, Inc.

"""Aggregate LiveWideEvent (schema v1) JSONL telemetry into phase0-baseline-metrics.json.

Reads wide events emitted by `cua-driver-live` when `CUA_DRIVER_TELEMETRY_JSONL`
is enabled (WP-0.2), validates schema v1 / zero-PII structural hygiene, computes
exact order-statistic percentiles (min, p50, p95, p99, max, mean) for internal
driver latencies, summarizes reliability/drop counters, and evaluates against
the QAS-1 and QAS-4 budgets defined in scale-plan.md.

Python 3.9+ standard library only. Never commit output artifacts into git.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASELINE_SCHEMA_VERSION = 1
EXPECTED_LIVE_EVENT_SCHEMA_VERSION = 1

QAS1_P50_BUDGET_US = 45_000.0
QAS1_P95_BUDGET_US = 120_000.0
QAS4_IDLE_KBPS_BUDGET = 15.0

ALLOWED_TOP_KEYS = frozenset(
    {
        "schema_version",
        "profile",
        "os",
        "capture_backend",
        "view",
        "window",
        "requested",
        "attempted",
        "completed",
        "unattempted",
        "missing_receipt",
        "is_error",
        "duration_ms",
        "marks_us",
        "outcome",
    }
)
ALLOWED_MARK_KEYS = frozenset(
    {
        "frame_captured_us",
        "media_enqueued_us",
        "model_first_token_us",
        "action_admitted_us",
        "policy_checked_us",
        "review_resolved_us",
        "os_dispatched_us",
        "ui_repainted_us",
    }
)
ALLOWED_OUTCOME_KEYS = frozenset(
    {
        "risk_tier",
        "guard_tier_invoked",
        "guard_verdict",
        "user_takeover_triggered",
        "takeover_latency_us",
        "overlay_exclusion_status",
        "dropped_preview_frames",
    }
)
ALLOWED_PROFILES = frozenset({"turn_based", "realtime_copilot"})
ALLOWED_OS = frozenset({"macos", "windows", "linux", "other"})
ALLOWED_BACKENDS = frozenset({"sck", "wgc", "xdamage", "sampled", "other"})
ALLOWED_RISK_TIERS = frozenset(
    {"read_only", "reversible_write", "ambiguous_write", "irreversible_write"}
)
ALLOWED_GUARD_TIERS = frozenset({"none", "tier1", "tier1_plus_tier2"})
ALLOWED_GUARD_VERDICTS = frozenset(
    {"allow", "review_confirmed", "review_rejected", "blocked"}
)
ALLOWED_EXCLUSION_STATUSES = frozenset({"clean", "not_present", "not_excluded"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_opt_int(value: Any) -> bool:
    return value is None or _is_int(value)


def percentile(sorted_values: list[float], q: float) -> float | None:
    """Compute percentile q in [0, 100] via linear interpolation (R-7)."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (q / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_values[lo])
    frac = rank - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def summarize_series(values: list[float]) -> dict[str, Any]:
    """Return count, min, p50, p95, p99, max, and mean for a numeric sample list."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    ordered = sorted(float(v) for v in values)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": round(percentile(ordered, 50.0) or 0.0, 2),
        "p95": round(percentile(ordered, 95.0) or 0.0, 2),
        "p99": round(percentile(ordered, 99.0) or 0.0, 2),
        "max": ordered[-1],
        "mean": round(sum(ordered) / len(ordered), 2),
    }


def _check_zero_pii_hygiene(record: dict[str, Any]) -> list[str]:
    """Verify record contains only allow-listed schema v1 keys and bounded enum values."""
    anomalies: list[str] = []
    extra_top = set(record.keys()) - ALLOWED_TOP_KEYS
    if extra_top:
        anomalies.append(f"unexpected top-level keys: {sorted(extra_top)}")
    if record.get("profile") not in ALLOWED_PROFILES:
        anomalies.append(f"unexpected profile: {record.get('profile')!r}")
    if record.get("os") not in ALLOWED_OS:
        anomalies.append(f"unexpected os: {record.get('os')!r}")
    backend = record.get("capture_backend")
    if backend is not None and backend not in ALLOWED_BACKENDS:
        anomalies.append(f"unexpected capture_backend: {backend!r}")

    marks = record.get("marks_us")
    if isinstance(marks, dict):
        extra_marks = set(marks.keys()) - ALLOWED_MARK_KEYS
        if extra_marks:
            anomalies.append(f"unexpected marks_us keys: {sorted(extra_marks)}")
        for k, v in marks.items():
            if not _is_opt_int(v):
                anomalies.append(f"non-integer mark {k}: {type(v).__name__}")
    else:
        anomalies.append("marks_us is not an object")

    outcome = record.get("outcome")
    if isinstance(outcome, dict):
        extra_outcome = set(outcome.keys()) - ALLOWED_OUTCOME_KEYS
        if extra_outcome:
            anomalies.append(f"unexpected outcome keys: {sorted(extra_outcome)}")
        if outcome.get("risk_tier") is not None and outcome.get("risk_tier") not in ALLOWED_RISK_TIERS:
            anomalies.append(f"unexpected risk_tier: {outcome.get('risk_tier')!r}")
        if outcome.get("guard_tier_invoked") not in ALLOWED_GUARD_TIERS:
            anomalies.append(f"unexpected guard_tier_invoked: {outcome.get('guard_tier_invoked')!r}")
        if (
            outcome.get("guard_verdict") is not None
            and outcome.get("guard_verdict") not in ALLOWED_GUARD_VERDICTS
        ):
            anomalies.append(f"unexpected guard_verdict: {outcome.get('guard_verdict')!r}")
        if outcome.get("overlay_exclusion_status") not in ALLOWED_EXCLUSION_STATUSES:
            anomalies.append(
                f"unexpected overlay_exclusion_status: {outcome.get('overlay_exclusion_status')!r}"
            )
    else:
        anomalies.append("outcome is not an object")

    return anomalies


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            sha = out.stdout.strip()
            return sha or None
    except OSError:
        pass
    return None


def _load_host_meta(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    candidate = Path(raw)
    if candidate.is_file():
        data = json.loads(candidate.read_text(encoding="utf-8"))
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--host-meta must decode to a JSON object")
    return data


def summarize_jsonl(
    jsonl_path: Path,
    *,
    idle_window_sec: float | None = None,
    host_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read a LiveWideEvent JSONL file and return the phase0-baseline-metrics payload."""
    meta_in = dict(host_meta or {})
    if idle_window_sec is None and isinstance(meta_in.get("idle_window_sec"), (int, float)):
        idle_window_sec = float(meta_in["idle_window_sec"])

    capture_to_enqueue_us: list[float] = []
    admit_to_dispatch_us: list[float] = []
    dispatch_to_repaint_us: list[float] = []
    driver_internal_total_us: list[float] = []
    duration_ms_samples: list[float] = []

    total_turns = 0
    malformed_lines = 0
    schema_anomalies = 0
    negative_delta_anomalies = 0
    error_turns = 0
    missing_receipt_turns = 0
    total_dropped_preview_frames = 0
    user_takeover_turns = 0
    total_requested_actions = 0
    total_attempted_actions = 0
    total_completed_actions = 0
    total_unattempted_actions = 0

    by_backend: Counter[str] = Counter()
    by_os: Counter[str] = Counter()
    by_profile: Counter[str] = Counter()

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                malformed_lines += 1
                continue
            if not isinstance(record, dict):
                malformed_lines += 1
                continue
            if record.get("schema_version") != EXPECTED_LIVE_EVENT_SCHEMA_VERSION:
                malformed_lines += 1
                continue
            marks = record.get("marks_us")
            outcome = record.get("outcome")
            if not isinstance(marks, dict) or not isinstance(outcome, dict):
                malformed_lines += 1
                continue

            anomalies = _check_zero_pii_hygiene(record)
            if anomalies:
                schema_anomalies += len(anomalies)

            total_turns += 1
            if record.get("is_error") is True:
                error_turns += 1
            if record.get("missing_receipt") is True:
                missing_receipt_turns += 1
            if _is_int(record.get("requested")):
                total_requested_actions += int(record["requested"])
            if _is_int(record.get("attempted")):
                total_attempted_actions += int(record["attempted"])
            if _is_int(record.get("completed")):
                total_completed_actions += int(record["completed"])
            if _is_int(record.get("unattempted")):
                total_unattempted_actions += int(record["unattempted"])
            if _is_int(record.get("duration_ms")):
                duration_ms_samples.append(float(record["duration_ms"]))

            dropped = outcome.get("dropped_preview_frames", 0)
            if _is_int(dropped) and dropped >= 0:
                total_dropped_preview_frames += int(dropped)
            if outcome.get("user_takeover_triggered") is True:
                user_takeover_turns += 1

            backend = record.get("capture_backend")
            by_backend[backend if isinstance(backend, str) else "none"] += 1
            os_name = record.get("os")
            by_os[os_name if isinstance(os_name, str) else "unknown"] += 1
            profile = record.get("profile")
            by_profile[profile if isinstance(profile, str) else "unknown"] += 1

            t0 = marks.get("frame_captured_us")
            t1 = marks.get("media_enqueued_us")
            t3 = marks.get("action_admitted_us")
            t6 = marks.get("os_dispatched_us")
            t7 = marks.get("ui_repainted_us")

            cap_enq: float | None = None
            if _is_int(t0) and _is_int(t1):
                delta = int(t1) - int(t0)
                if delta >= 0:
                    cap_enq = float(delta)
                    capture_to_enqueue_us.append(cap_enq)
                else:
                    negative_delta_anomalies += 1

            adm_disp: float | None = None
            if _is_int(t3) and _is_int(t6):
                delta = int(t6) - int(t3)
                if delta >= 0:
                    adm_disp = float(delta)
                    admit_to_dispatch_us.append(adm_disp)
                else:
                    negative_delta_anomalies += 1

            if _is_int(t6) and _is_int(t7):
                delta = int(t7) - int(t6)
                if delta >= 0:
                    dispatch_to_repaint_us.append(float(delta))
                else:
                    negative_delta_anomalies += 1

            if cap_enq is not None and adm_disp is not None:
                driver_internal_total_us.append(cap_enq + adm_disp)

    total_summary = summarize_series(driver_internal_total_us)
    obs_p50 = total_summary["p50"]
    obs_p95 = total_summary["p95"]
    if obs_p50 is not None and obs_p95 is not None:
        p50_pass = obs_p50 <= QAS1_P50_BUDGET_US
        p95_pass = obs_p95 <= QAS1_P95_BUDGET_US
        qas1_status = "pass" if (p50_pass and p95_pass) else "fail"
    else:
        p50_pass = None
        p95_pass = None
        qas1_status = "insufficient_data"

    idle_bytes = meta_in.get("idle_bytes")
    idle_kbps: float | None = None
    if (
        isinstance(idle_bytes, (int, float))
        and not isinstance(idle_bytes, bool)
        and idle_window_sec is not None
        and idle_window_sec > 0
    ):
        idle_kbps = round((float(idle_bytes) / 1024.0) / float(idle_window_sec), 3)
    if idle_kbps is not None:
        qas4_pass: bool | None = idle_kbps <= QAS4_IDLE_KBPS_BUDGET
        qas4_status = "pass" if qas4_pass else "fail"
    else:
        qas4_pass = None
        qas4_status = "not_measured"

    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "metadata": {
            "source_jsonl": str(jsonl_path),
            "host_os": platform.system().lower(),
            "host_release": platform.release(),
            "host_machine": platform.machine(),
            "python_version": platform.python_version(),
            "git_commit": _git_commit(),
            "host_meta": meta_in,
        },
        "baseline_groups": {
            "group1_internal_latency_us": {
                "capture_to_enqueue_us": summarize_series(capture_to_enqueue_us),
                "admit_to_dispatch_us": summarize_series(admit_to_dispatch_us),
                "dispatch_to_repaint_us": summarize_series(dispatch_to_repaint_us),
                "driver_internal_total_us": total_summary,
                "duration_ms": summarize_series(duration_ms_samples),
            },
            "group2_idle_bandwidth": {
                "idle_window_sec": idle_window_sec,
                "idle_bytes": idle_bytes,
                "idle_kbps": idle_kbps,
            },
            "group3_turn_payload": {
                "avg_a11y_chars_per_turn": meta_in.get("avg_a11y_chars_per_turn"),
                "avg_image_bytes_per_turn": meta_in.get("avg_image_bytes_per_turn"),
            },
            "group4_task_outcomes": {
                "total_turns": total_turns,
                "error_turns": error_turns,
                "missing_receipt_turns": missing_receipt_turns,
                "total_dropped_preview_frames": total_dropped_preview_frames,
                "user_takeover_turns": user_takeover_turns,
                "total_requested_actions": total_requested_actions,
                "total_attempted_actions": total_attempted_actions,
                "total_completed_actions": total_completed_actions,
                "total_unattempted_actions": total_unattempted_actions,
                "by_capture_backend": dict(sorted(by_backend.items())),
                "by_os": dict(sorted(by_os.items())),
                "by_profile": dict(sorted(by_profile.items())),
                "wall_time_sec": meta_in.get("wall_time_sec"),
                "model_turns": meta_in.get("model_turns"),
                "a22_background_pass_rate": meta_in.get("a22_background_pass_rate"),
            },
            "group5_host_footprint": {
                "ram_gb": meta_in.get("ram_gb"),
                "cpu_pct": meta_in.get("cpu_pct"),
                "peak_rss_mb": meta_in.get("peak_rss_mb"),
            },
        },
        "pii_hygiene": {
            "malformed_lines": malformed_lines,
            "schema_anomalies": schema_anomalies,
            "negative_delta_anomalies": negative_delta_anomalies,
            "zero_pii_schema_clean": schema_anomalies == 0,
        },
        "qas_evaluation": {
            "qas1_latency": {
                "p50_budget_us": QAS1_P50_BUDGET_US,
                "p95_budget_us": QAS1_P95_BUDGET_US,
                "observed_p50_us": obs_p50,
                "observed_p95_us": obs_p95,
                "p50_pass": p50_pass,
                "p95_pass": p95_pass,
                "status": qas1_status,
            },
            "qas4_idle_bandwidth": {
                "budget_kbps": QAS4_IDLE_KBPS_BUDGET,
                "observed_kbps": idle_kbps,
                "pass": qas4_pass,
                "status": qas4_status,
            },
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate CUA_DRIVER_TELEMETRY_JSONL LiveWideEvent (schema v1) records "
            "into phase0-baseline-metrics.json."
        )
    )
    parser.add_argument(
        "--telemetry-jsonl",
        required=True,
        type=Path,
        help="Path to JSONL file emitted via CUA_DRIVER_TELEMETRY_JSONL.",
    )
    parser.add_argument(
        "--idle-window-sec",
        type=float,
        default=None,
        help="Optional idle observation window in seconds for QAS-4 bandwidth calculation.",
    )
    parser.add_argument(
        "--host-meta",
        type=str,
        default=None,
        help="Optional JSON file path or inline JSON object with host/benchmark baseline fields.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for phase0-baseline-metrics.json (prints to stdout if omitted).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.telemetry_jsonl.is_file():
        print(f"error: telemetry JSONL not found: {args.telemetry_jsonl}", file=sys.stderr)
        return 2
    try:
        host_meta = _load_host_meta(args.host_meta)
    except (OSError, ValueError) as exc:
        print(f"error: invalid --host-meta: {exc}", file=sys.stderr)
        return 2

    report = summarize_jsonl(
        args.telemetry_jsonl,
        idle_window_sec=args.idle_window_sec,
        host_meta=host_meta,
    )
    rendered = json.dumps(report, indent=2, sort_keys=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
