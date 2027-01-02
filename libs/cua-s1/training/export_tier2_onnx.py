"""Export a safetensors ``cua_s1.nano`` checkpoint to ONNX INT8 + ``tier2-manifest.json``.

Usage examples:
  python libs/cua-s1/training/export_tier2_onnx.py \\
      --checkpoint runs/cua-s1-nano/base \\
      --output-dir dist/tier2-guard \\
      --ort-library /path/to/libonnxruntime.so \\
      --runtime-library-version 1.22.0 \\
      --calibration-logits evals/val_logits.json

  python libs/cua-s1/training/export_tier2_onnx.py \\
      --synthetic \\
      --output-dir /tmp/tier2-smoke \\
      --runtime-library-version 1.22.0 \\
      --runtime-library-sha256 0000...0000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

COMPONENT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = COMPONENT_ROOT / "python" / "src"
for _root in (str(SOURCE_ROOT), str(COMPONENT_ROOT)):
    if _root not in sys.path:
        sys.path.insert(0, _root)

from cua_s1.nano import load_nano_checkpoint, make_nano_system  # noqa: E402
from cua_s1.onnx_export import (  # noqa: E402
    DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD,
    DEFAULT_TIER2_INTRA_THREADS,
    DEFAULT_TIER2_LOW_RISK_THRESHOLD,
    DEFAULT_TIER2_MAX_OPTION_BYTES,
    DEFAULT_TIER2_MAX_SEQ_BYTES,
    DEFAULT_TIER2_MIN_CONFIDENCE,
    DEFAULT_TIER2_TEMPERATURE,
    export_nano_text_onnx,
    quantize_onnx_int8,
    write_tier2_manifest,
)
from evals.metrics import fit_temperature_scaling  # noqa: E402


def _load_calibration_payload(path: Path) -> tuple[list[list[float]], list[int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        logits = payload.get("logits")
        labels = payload.get("labels")
        if not isinstance(logits, list) or not isinstance(labels, list):
            raise ValueError("calibration JSON object must contain 'logits' and 'labels' lists")
        return logits, labels
    if isinstance(payload, list):
        logits_rows: list[list[float]] = []
        label_rows: list[int] = []
        for item in payload:
            if not isinstance(item, dict) or "logits" not in item or "label" not in item:
                raise ValueError(
                    "calibration JSON list entries must be objects with 'logits' and 'label'"
                )
            logits_rows.append(item["logits"])
            label_rows.append(item["label"])
        return logits_rows, label_rows
    raise ValueError("calibration JSON must be an object or a list of {logits, label} objects")


def run_export(args: argparse.Namespace) -> dict[str, Any]:
    if args.checkpoint is not None:
        scorer, _collator, config = load_nano_checkpoint(args.checkpoint, "cpu")
    else:
        torch.manual_seed(args.seed)
        config = {
            "width": args.width,
            "rank": args.rank,
            "context_tokens": args.context_tokens,
            "option_tokens": args.option_tokens,
        }
        scorer, _collator = make_nano_system(config, "cpu")
        scorer.eval()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "cua-s1-nano-guard.onnx"
    export_summary = export_nano_text_onnx(
        scorer,
        fp32_path,
        opset_version=args.opset_version,
        validate_parity=not args.skip_parity,
    )

    deployed_onnx = fp32_path
    quantized = False
    if args.quantize_int8:
        int8_path = output_dir / "cua-s1-nano-guard-int8.onnx"
        deployed_onnx = quantize_onnx_int8(fp32_path, int8_path)
        quantized = True

    calibration: dict[str, float] | None = None
    temperature = args.temperature
    if args.calibration_logits is not None:
        cal_logits, cal_labels = _load_calibration_payload(args.calibration_logits)
        calibration = fit_temperature_scaling(cal_logits, cal_labels)
        if temperature is None:
            temperature = float(calibration["temperature"])
    if temperature is None:
        temperature = DEFAULT_TIER2_TEMPERATURE

    manifest_path = output_dir / "tier2-manifest.json"
    manifest = write_tier2_manifest(
        manifest_path,
        onnx_path=deployed_onnx,
        model_name=args.model_name,
        model_version=args.model_version,
        license=args.license,
        runtime_library_version=args.runtime_library_version,
        runtime_library_sha256=args.runtime_library_sha256,
        ort_library_path=args.ort_library,
        intra_threads=args.intra_threads,
        temperature=temperature,
        low_risk_threshold=args.low_risk_threshold,
        min_confidence=args.min_confidence,
        abstention_entropy_threshold=args.abstention_entropy_threshold,
        max_seq_bytes=int(config.get("context_tokens", DEFAULT_TIER2_MAX_SEQ_BYTES)),
        max_option_bytes=int(config.get("option_tokens", DEFAULT_TIER2_MAX_OPTION_BYTES)),
    )

    report: dict[str, Any] = {
        "fp32_onnx": str(fp32_path),
        "deployed_onnx": str(deployed_onnx),
        "quantized_int8": quantized,
        "manifest_path": str(manifest_path),
        "export": export_summary,
        "manifest": manifest,
    }
    if calibration is not None:
        report["calibration"] = calibration

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="Safetensors nano checkpoint directory or model.safetensors path (no .pt pickle).",
    )
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="Construct a deterministic synthetic NanoScorer for offline smoke export.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="cua-s1-nano-guard")
    parser.add_argument("--model-version", default="0.1.0")
    parser.add_argument("--license", default="Apache-2.0")
    parser.add_argument(
        "--quantize-int8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Dynamically quantize MatMul/Gemm weights to INT8 (default: enabled).",
    )
    parser.add_argument("--opset-version", type=int, default=17)
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Skip ONNX Runtime FP32 parity verification.",
    )
    parser.add_argument(
        "--calibration-logits",
        type=Path,
        default=None,
        help="Optional validation logits JSON for temperature scaling (fits ECE/NLL).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Explicit calibration temperature (overrides --calibration-logits if set).",
    )
    parser.add_argument("--ort-library", type=Path, default=None)
    parser.add_argument("--runtime-library-version", default="1.22.0")
    parser.add_argument("--runtime-library-sha256", default=None)
    parser.add_argument("--intra-threads", type=int, default=DEFAULT_TIER2_INTRA_THREADS)
    parser.add_argument(
        "--low-risk-threshold", type=float, default=DEFAULT_TIER2_LOW_RISK_THRESHOLD
    )
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_TIER2_MIN_CONFIDENCE)
    parser.add_argument(
        "--abstention-entropy-threshold",
        type=float,
        default=DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD,
    )
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--context-tokens", type=int, default=DEFAULT_TIER2_MAX_SEQ_BYTES)
    parser.add_argument("--option-tokens", type=int, default=DEFAULT_TIER2_MAX_OPTION_BYTES)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--report", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = run_export(args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
