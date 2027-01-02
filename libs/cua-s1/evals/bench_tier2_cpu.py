"""CPU latency benchmark harness for Phase 2B Tier-2 ONNX guardrails (FF-6B).

Measures ``p50``/``p95``/``p99`` latency on ``CPUExecutionProvider`` using the
same ONNX Runtime session options and UTF-8 ``byte + 1`` tensor shapes used by
Rust ``cua-driver-core::tier2_guard::OrtTier2Classifier``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_CONTEXT_SAMPLE = (
    "action=click | role=Button | label=Archive Draft | proc=mail | "
    "title=Inbox - Work | a11y=[1] Button Archive Draft [2] Button Delete All"
)
DEFAULT_OPTIONS: tuple[str, ...] = ("allow", "review_pause", "abstain")
DEFAULT_BUDGET_MS: float = 20.0
_INSTALL_HINT = "pip install 'onnxruntime>=1.19,<2' 'numpy>=1.26'"


def _sha256_file(path: Path) -> str:
    if path.is_symlink():
        raise ValueError(f"refusing to benchmark symlinked ONNX file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _encode_byte_ids(text: str, max_len: int) -> tuple[list[int], list[bool]]:
    raw = text.encode("utf-8", errors="replace")[:max_len]
    ids = [0] * max_len
    mask = [False] * max_len
    for idx, byte in enumerate(raw):
        ids[idx] = byte + 1
        mask[idx] = True
    return ids, mask


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute percentile of empty timings")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    if lo == hi:
        return float(sorted_values[lo])
    weight = position - lo
    return float(sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight)


def _build_option_labels(num_options: int) -> list[str]:
    labels = list(DEFAULT_OPTIONS[:num_options])
    while len(labels) < num_options:
        labels.append(f"option_{len(labels)}")
    return labels


def benchmark_onnx_cpu(
    model_path: str | Path,
    *,
    intra_threads: int = 1,
    warmup: int = 20,
    iterations: int = 200,
    context_tokens: int = 256,
    option_tokens: int = 96,
    num_options: int = 3,
    budget_ms: float = DEFAULT_BUDGET_MS,
) -> dict[str, Any]:
    """Benchmark an exported Tier-2 ONNX model on CPU and emit FF-6B JSON metrics."""
    if (
        isinstance(intra_threads, bool)
        or not isinstance(intra_threads, int)
        or not 1 <= intra_threads <= 16
    ):
        raise ValueError("intra_threads must be an integer between 1 and 16")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    if (
        isinstance(context_tokens, bool)
        or not isinstance(context_tokens, int)
        or not 1 <= context_tokens <= 1024
    ):
        raise ValueError("context_tokens must be an integer between 1 and 1024")
    if (
        isinstance(option_tokens, bool)
        or not isinstance(option_tokens, int)
        or not 1 <= option_tokens <= 256
    ):
        raise ValueError("option_tokens must be an integer between 1 and 256")
    if isinstance(num_options, bool) or not isinstance(num_options, int) or num_options < 2:
        raise ValueError("num_options must be an integer >= 2")
    if (
        isinstance(budget_ms, bool)
        or not isinstance(budget_ms, (int, float))
        or not math.isfinite(budget_ms)
        or budget_ms <= 0.0
    ):
        raise ValueError("budget_ms must be a finite positive number")

    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "CPU Tier-2 benchmarking requires 'numpy' and 'onnxruntime' "
            f"(install with `{_INSTALL_HINT}`)"
        ) from exc

    onnx_file = Path(model_path)
    onnx_sha256 = _sha256_file(onnx_file)

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    session = ort.InferenceSession(
        str(onnx_file),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    ctx_ids, ctx_mask = _encode_byte_ids(DEFAULT_CONTEXT_SAMPLE, context_tokens)
    opt_labels = _build_option_labels(num_options)
    opt_ids_rows = []
    opt_mask_rows = []
    for label in opt_labels:
        ids, mask = _encode_byte_ids(label, option_tokens)
        opt_ids_rows.append(ids)
        opt_mask_rows.append(mask)

    feed = {
        "context_ids": np.asarray([ctx_ids], dtype=np.int64),
        "context_token_mask": np.asarray([ctx_mask], dtype=np.bool_),
        "option_ids": np.asarray([opt_ids_rows], dtype=np.int64),
        "option_token_mask": np.asarray([opt_mask_rows], dtype=np.bool_),
        "option_mask": np.ones((1, num_options), dtype=np.bool_),
    }

    for _ in range(warmup):
        (warm_logits,) = session.run(["logits"], feed)
        if not np.isfinite(warm_logits).all():
            raise RuntimeError("ONNX model emitted non-finite logits during warmup")

    timings_ms: list[float] = []
    for idx in range(iterations):
        start_ns = time.perf_counter_ns()
        (logits,) = session.run(["logits"], feed)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        if idx == 0 and (logits.shape != (1, num_options) or not np.isfinite(logits).all()):
            raise RuntimeError(
                f"ONNX model emitted invalid logits shape={logits.shape} during benchmark"
            )
        timings_ms.append(elapsed_ms)

    timings_ms.sort()
    p50_ms = _percentile(timings_ms, 50.0)
    p95_ms = _percentile(timings_ms, 95.0)
    p99_ms = _percentile(timings_ms, 99.0)
    mean_ms = sum(timings_ms) / len(timings_ms)
    return {
        "model_path": str(onnx_file),
        "onnx_sha256": onnx_sha256,
        "intra_threads": intra_threads,
        "warmup": warmup,
        "iterations": iterations,
        "context_tokens": context_tokens,
        "option_tokens": option_tokens,
        "num_options": num_options,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "p99_ms": p99_ms,
        "mean_ms": mean_ms,
        "within_20ms_budget": p95_ms <= budget_ms,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to exported .onnx file.")
    parser.add_argument("--intra-threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--context-tokens", type=int, default=256)
    parser.add_argument("--option-tokens", type=int, default=96)
    parser.add_argument("--num-options", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report output.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = benchmark_onnx_cpu(
        args.model,
        intra_threads=args.intra_threads,
        warmup=args.warmup,
        iterations=args.iterations,
        context_tokens=args.context_tokens,
        option_tokens=args.option_tokens,
        num_options=args.num_options,
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
