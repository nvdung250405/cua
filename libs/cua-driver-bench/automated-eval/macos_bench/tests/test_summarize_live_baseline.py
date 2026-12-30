# SPDX-License-Identifier: FSL-1.1-MIT
# Copyright (c) 2026 Cua AI, Inc.

"""Unit tests for tools/summarize_live_baseline.py (WP-0.4 baseline aggregator)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools"
sys.path.insert(0, str(TOOLS))

import summarize_live_baseline as agg  # noqa: E402


def make_wide_event(
    *,
    t0: int | None = -20_000,
    t1: int | None = -18_000,
    t3: int | None = 0,
    t6: int | None = 10_000,
    t7: int | None = 25_000,
    duration_ms: int = 30,
    capture_backend: str | None = "wgc",
    os_name: str = "windows",
    profile: str = "turn_based",
    is_error: bool = False,
    missing_receipt: bool = False,
    dropped_preview_frames: int = 0,
    user_takeover_triggered: bool = False,
    requested: int = 1,
    attempted: int = 1,
    completed: int = 1,
    unattempted: int = 0,
) -> dict:
    """Construct a payload matching Rust LiveWideEvent (schema v1) in live_telemetry.rs."""
    return {
        "schema_version": 1,
        "profile": profile,
        "os": os_name,
        "capture_backend": capture_backend,
        "view": 1,
        "window": 42,
        "requested": requested,
        "attempted": attempted,
        "completed": completed,
        "unattempted": unattempted,
        "missing_receipt": missing_receipt,
        "is_error": is_error,
        "duration_ms": duration_ms,
        "marks_us": {
            "frame_captured_us": t0,
            "media_enqueued_us": t1,
            "model_first_token_us": None,
            "action_admitted_us": t3,
            "policy_checked_us": None,
            "review_resolved_us": None,
            "os_dispatched_us": t6,
            "ui_repainted_us": t7,
        },
        "outcome": {
            "risk_tier": None,
            "guard_tier_invoked": "none",
            "guard_verdict": None,
            "user_takeover_triggered": user_takeover_triggered,
            "takeover_latency_us": None,
            "overlay_exclusion_status": "not_present",
            "dropped_preview_frames": dropped_preview_frames,
        },
    }


class SummarizeLiveBaselineTests(unittest.TestCase):
    def test_parses_rust_live_wide_event_with_negative_t0_missing_t7_and_malformed_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "events.jsonl"
            lines = [
                "",
                "   ",
                "{not valid json",
                json.dumps({"schema_version": 99, "marks_us": {}, "outcome": {}}),
                json.dumps(
                    make_wide_event(
                        t0=-250_000,
                        t1=-248_500,
                        t3=0,
                        t6=12_000,
                        t7=None,
                        capture_backend="sck",
                        os_name="macos",
                        dropped_preview_frames=3,
                    )
                ),
                json.dumps(
                    make_wide_event(
                        t0=-100_000,
                        t1=-97_000,
                        t3=0,
                        t6=18_000,
                        t7=48_000,
                        capture_backend="wgc",
                        os_name="windows",
                        is_error=True,
                        missing_receipt=True,
                        user_takeover_triggered=True,
                        dropped_preview_frames=2,
                        requested=3,
                        attempted=2,
                        completed=1,
                        unattempted=1,
                    )
                ),
            ]
            jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            report = agg.summarize_jsonl(jsonl)
            g1 = report["baseline_groups"]["group1_internal_latency_us"]
            g4 = report["baseline_groups"]["group4_task_outcomes"]

            self.assertEqual(g4["total_turns"], 2)
            self.assertEqual(report["pii_hygiene"]["malformed_lines"], 2)
            self.assertTrue(report["pii_hygiene"]["zero_pii_schema_clean"])
            self.assertEqual(g4["error_turns"], 1)
            self.assertEqual(g4["missing_receipt_turns"], 1)
            self.assertEqual(g4["total_dropped_preview_frames"], 5)
            self.assertEqual(g4["user_takeover_turns"], 1)
            self.assertEqual(g4["by_capture_backend"], {"sck": 1, "wgc": 1})
            self.assertEqual(g4["by_os"], {"macos": 1, "windows": 1})

            # t1 - t0: [1500, 3000], t6 - t3: [12000, 18000], t7 - t6: [30000]
            self.assertEqual(g1["capture_to_enqueue_us"]["min"], 1500.0)
            self.assertEqual(g1["capture_to_enqueue_us"]["max"], 3000.0)
            self.assertEqual(g1["admit_to_dispatch_us"]["min"], 12000.0)
            self.assertEqual(g1["admit_to_dispatch_us"]["max"], 18000.0)
            self.assertEqual(g1["dispatch_to_repaint_us"]["count"], 1)
            self.assertEqual(g1["dispatch_to_repaint_us"]["p50"], 30000.0)
            # driver_internal_total_us: [13500, 21000] -> passes QAS-1
            self.assertEqual(g1["driver_internal_total_us"]["min"], 13500.0)
            self.assertEqual(g1["driver_internal_total_us"]["max"], 21000.0)
            self.assertEqual(report["qas_evaluation"]["qas1_latency"]["status"], "pass")

    def test_percentiles_accurately_capture_outliers_in_p95_and_p99(self) -> None:
        # 95 fast turns (10ms total), 4 medium turns (50ms), 1 severe outlier (250ms).
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "outliers.jsonl"
            events = []
            for _ in range(95):
                events.append(make_wide_event(t0=-5_000, t1=-4_000, t3=0, t6=9_000, t7=14_000))
            for _ in range(4):
                events.append(make_wide_event(t0=-5_000, t1=-4_000, t3=0, t6=49_000, t7=60_000))
            events.append(make_wide_event(t0=-5_000, t1=-4_000, t3=0, t6=249_000, t7=300_000))
            jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            report = agg.summarize_jsonl(jsonl)
            total = report["baseline_groups"]["group1_internal_latency_us"]["driver_internal_total_us"]
            self.assertEqual(total["count"], 100)
            self.assertEqual(total["min"], 10_000.0)
            self.assertEqual(total["p50"], 10_000.0)
            # R-7 rank for p95 on 100 items: 0.95 * 99 = 94.05 -> 95% of 10_000 + 5% of 50_000 = 12_000
            self.assertAlmostEqual(total["p95"], 12_000.0, places=2)
            # R-7 rank for p99 on 100 items: 0.99 * 99 = 98.01 -> 99% of 50_000 + 1% of 250_000 = 52_000
            self.assertAlmostEqual(total["p99"], 52_000.0, places=2)
            self.assertEqual(total["max"], 250_000.0)
            self.assertGreater(total["p99"], total["p50"] * 5)

            # Now test a dataset where p95 violates QAS-1 (> 120_000 us).
            bad_jsonl = Path(tmp) / "slow_p95.jsonl"
            slow_events = [
                make_wide_event(t0=-2_000, t1=-1_000, t3=0, t6=20_000, t7=30_000) for _ in range(90)
            ] + [
                make_wide_event(t0=-2_000, t1=-1_000, t3=0, t6=150_000, t7=180_000) for _ in range(10)
            ]
            bad_jsonl.write_text("\n".join(json.dumps(e) for e in slow_events) + "\n", encoding="utf-8")
            bad_report = agg.summarize_jsonl(bad_jsonl)
            qas1 = bad_report["qas_evaluation"]["qas1_latency"]
            self.assertTrue(qas1["p50_pass"])
            self.assertFalse(qas1["p95_pass"])
            self.assertEqual(qas1["status"], "fail")

    def test_cli_writes_valid_phase0_baseline_metrics_json_to_tempfile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl = tmp_dir / "telemetry.jsonl"
            out_json = tmp_dir / "out" / "phase0-baseline-metrics.json"
            host_meta_path = tmp_dir / "host_meta.json"
            jsonl.write_text(
                json.dumps(make_wide_event(t0=-10_000, t1=-8_000, t3=0, t6=15_000, t7=30_000)) + "\n",
                encoding="utf-8",
            )
            host_meta_path.write_text(
                json.dumps(
                    {
                        "ram_gb": 16,
                        "cpu_pct": 4.2,
                        "peak_rss_mb": 145.5,
                        "idle_bytes": 307_200,
                        "avg_a11y_chars_per_turn": 4200,
                        "avg_image_bytes_per_turn": 95_000,
                        "wall_time_sec": 38.4,
                        "model_turns": 6,
                        "a22_background_pass_rate": 1.0,
                    }
                ),
                encoding="utf-8",
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS / "summarize_live_baseline.py"),
                    "--telemetry-jsonl",
                    str(jsonl),
                    "--idle-window-sec",
                    "60",
                    "--host-meta",
                    str(host_meta_path),
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(
                payload["baseline_groups"]["group2_idle_bandwidth"]["idle_kbps"], 5.0
            )
            self.assertEqual(payload["qas_evaluation"]["qas4_idle_bandwidth"]["status"], "pass")
            self.assertEqual(payload["qas_evaluation"]["qas1_latency"]["status"], "pass")
            self.assertEqual(payload["baseline_groups"]["group5_host_footprint"]["ram_gb"], 16)
            self.assertTrue(payload["pii_hygiene"]["zero_pii_schema_clean"])

    def test_detects_schema_or_pii_hygiene_anomaly_on_unexpected_field(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "dirty.jsonl"
            dirty = make_wide_event()
            dirty["raw_user_text"] = "should-never-exist"
            jsonl.write_text(json.dumps(dirty) + "\n", encoding="utf-8")

            report = agg.summarize_jsonl(jsonl)
            self.assertFalse(report["pii_hygiene"]["zero_pii_schema_clean"])
            self.assertGreaterEqual(report["pii_hygiene"]["schema_anomalies"], 1)


if __name__ == "__main__":
    unittest.main()
