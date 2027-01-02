"""ONNX FP32/INT8 export and pinned manifest generation for Cua-S1-Nano text guardrails.

This module exports strictly the byte-level text modality of ``NanoScorer``
(``NanoTextContextEncoder`` + ``NanoOptionEncoder`` + ``AttentionHead``) to
ONNX opset 17 so Rust ``cua-driver-core::tier2_guard::OrtTier2Classifier`` can
run synchronous CPU guardrails within a 20 ms budget without any vision
backbone or external tokenizer.

``onnx`` and ``onnxruntime`` are imported lazily so default offline test suites
and non-ONNX installations keep working without extra dependencies.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import re
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .nano import NanoScorer, _byte_ids

ONNX_MASK_VALUE: float = -1e9

TIER2_MANIFEST_SCHEMA_VERSION: int = 1
DEFAULT_TIER2_MAX_SEQ_BYTES: int = 256
MAX_TIER2_MAX_SEQ_BYTES: int = 1024
DEFAULT_TIER2_MAX_OPTION_BYTES: int = 96
MAX_TIER2_MAX_OPTION_BYTES: int = 256
DEFAULT_TIER2_INTRA_THREADS: int = 1
MAX_TIER2_INTRA_THREADS: int = 16
DEFAULT_TIER2_TEMPERATURE: float = 1.0
DEFAULT_TIER2_LOW_RISK_THRESHOLD: float = 0.25
DEFAULT_TIER2_MIN_CONFIDENCE: float = 0.70
DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD: float = 0.50
MAX_TIER2_MANIFEST_TEXT_CHARS: int = 128
MAX_TIER2_MANIFEST_PATH_CHARS: int = 256

INPUT_NAMES: tuple[str, ...] = (
    "context_ids",
    "context_token_mask",
    "option_ids",
    "option_token_mask",
    "option_mask",
)
OUTPUT_NAMES: tuple[str, ...] = ("logits",)
DEFAULT_TIER2_OPTIONS: tuple[str, ...] = ("allow", "review_pause", "abstain")

TIER2_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "model_name",
        "model_version",
        "license",
        "onnx_path",
        "onnx_sha256",
        "runtime_library_version",
        "runtime_library_sha256",
        "intra_threads",
        "temperature",
        "low_risk_threshold",
        "min_confidence",
        "abstention_entropy_threshold",
        "max_seq_bytes",
        "max_option_bytes",
    }
)

_EXPECTED_ORT_INPUT_TYPES: dict[str, str] = {
    "context_ids": "tensor(int64)",
    "context_token_mask": "tensor(bool)",
    "option_ids": "tensor(int64)",
    "option_token_mask": "tensor(bool)",
    "option_mask": "tensor(bool)",
}
_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_INSTALL_HINT = "pip install 'onnx>=1.16,<2' 'onnxruntime>=1.19,<2'"


def _require_onnx() -> Any:
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError(
            f"ONNX export requires the optional 'onnx' package (install with `{_INSTALL_HINT}`)"
        ) from exc
    return onnx


def _require_onnxruntime() -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "ONNX Runtime verification/quantization requires the optional 'onnxruntime' "
            f"package (install with `{_INSTALL_HINT}`)"
        ) from exc
    return ort


def _optional_onnxruntime() -> Any | None:
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    return ort


class NanoTextOnnxWrapper(nn.Module):
    """ONNX-safe text-only wrapper over ``NanoScorer``.

    Excludes ``visual_proj`` completely, avoids in-place mask mutation and
    ``torch.einsum``, and replaces ``torch.finfo(float32).min`` with finite
    ``ONNX_MASK_VALUE`` (``-1e9``) so INT8 dynamic quantization never produces
    ``NaN`` while maintaining FP32 parity ``< 1e-4`` on all valid options.
    """

    def __init__(self, scorer: NanoScorer) -> None:
        super().__init__()
        if not isinstance(scorer, NanoScorer):
            raise TypeError(f"expected NanoScorer, got {type(scorer).__name__}")
        scorer.eval()
        self.text_context_encoder = scorer.text_context_encoder
        self.option_encoder = scorer.option_encoder
        self.context_norm = scorer.head.context_norm
        self.option_norm = scorer.head.option_norm
        self.query = scorer.head.query
        self.key = scorer.head.key
        self.value = scorer.head.value
        self.rank = scorer.head.rank
        self.context_tokens = scorer.context_tokens
        self.option_tokens = scorer.option_tokens
        self.eval()

    def forward(
        self,
        context_ids: torch.Tensor,
        context_token_mask: torch.Tensor,
        option_ids: torch.Tensor,
        option_token_mask: torch.Tensor,
        option_mask: torch.Tensor,
    ) -> torch.Tensor:
        context_positions = torch.arange(context_ids.shape[1], device=context_ids.device)
        safe_context_mask = context_token_mask | (context_positions == 0).unsqueeze(0)
        context_embedded = self.text_context_encoder.embedding(
            context_ids
        ) + self.text_context_encoder.position(context_positions)
        context = self.text_context_encoder.encoder(
            context_embedded,
            src_key_padding_mask=~safe_context_mask,
        )

        batch_size, option_count, token_count = option_ids.shape
        flat_ids = option_ids.reshape(batch_size * option_count, token_count)
        flat_mask = option_token_mask.reshape(batch_size * option_count, token_count)
        option_positions = torch.arange(token_count, device=option_ids.device)
        safe_option_mask = flat_mask | (option_positions == 0).unsqueeze(0)
        option_embedded = self.option_encoder.embedding(flat_ids) + self.option_encoder.position(
            option_positions
        )
        option_hidden = self.option_encoder.encoder(
            option_embedded,
            src_key_padding_mask=~safe_option_mask,
        )
        weights = flat_mask.unsqueeze(-1).float()
        pooled = (option_hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        options = pooled.reshape(batch_size, option_count, -1)

        scale = 1.0 / math.sqrt(self.rank)
        normed_context = self.context_norm(context.float())
        normed_options = self.option_norm(options.float())
        query = self.query(normed_options)
        key = self.key(normed_context)
        value = self.value(normed_context)
        scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~context_token_mask.unsqueeze(1), ONNX_MASK_VALUE)
        attended = torch.matmul(torch.softmax(scores, dim=-1), value)
        logits = (query * attended).sum(dim=-1) * scale
        return logits.masked_fill(~option_mask, ONNX_MASK_VALUE)


def encode_text_guard_batch(
    contexts: Sequence[str],
    option_rows: Sequence[Sequence[str]],
    *,
    context_tokens: int,
    option_tokens: int,
) -> dict[str, torch.Tensor]:
    """Encode text contexts and option sets using ``cua_s1.nano._byte_ids``."""
    if not contexts or len(contexts) != len(option_rows):
        raise ValueError("contexts and option_rows must be non-empty and equally sized")
    if context_tokens <= 0 or option_tokens <= 0:
        raise ValueError("token limits must be positive")
    max_options = max(len(row) for row in option_rows)
    if max_options < 2:
        raise ValueError("at least 2 candidate options are required")

    batch = len(contexts)
    context_ids = torch.zeros((batch, context_tokens), dtype=torch.int64)
    option_ids = torch.zeros((batch, max_options, option_tokens), dtype=torch.int64)
    option_mask = torch.zeros((batch, max_options), dtype=torch.bool)

    for row_idx, context in enumerate(contexts):
        tokens = _byte_ids(context, context_tokens)
        if tokens:
            context_ids[row_idx, : len(tokens)] = torch.tensor(tokens, dtype=torch.int64)

    for row_idx, options in enumerate(option_rows):
        option_mask[row_idx, : len(options)] = True
        for col_idx, option in enumerate(options):
            tokens = _byte_ids(option, option_tokens)
            if tokens:
                option_ids[row_idx, col_idx, : len(tokens)] = torch.tensor(
                    tokens, dtype=torch.int64
                )

    return {
        "context_ids": context_ids,
        "context_token_mask": context_ids.ne(0),
        "option_ids": option_ids,
        "option_token_mask": option_ids.ne(0),
        "option_mask": option_mask,
    }


def _verify_onnx_graph_io(onnx_module: Any, model_path: Path) -> None:
    model = onnx_module.load(str(model_path))
    onnx_module.checker.check_model(model)
    expected_input_elem_types = {
        "context_ids": onnx_module.TensorProto.INT64,
        "context_token_mask": onnx_module.TensorProto.BOOL,
        "option_ids": onnx_module.TensorProto.INT64,
        "option_token_mask": onnx_module.TensorProto.BOOL,
        "option_mask": onnx_module.TensorProto.BOOL,
    }
    initializer_names = {init.name for init in model.graph.initializer}
    graph_inputs = [inp for inp in model.graph.input if inp.name not in initializer_names]
    actual_input_names = tuple(inp.name for inp in graph_inputs)
    if actual_input_names != INPUT_NAMES:
        raise RuntimeError(
            f"ONNX input names mismatch: expected {INPUT_NAMES}, got {actual_input_names}"
        )
    for inp in graph_inputs:
        elem_type = inp.type.tensor_type.elem_type
        expected_type = expected_input_elem_types[inp.name]
        if elem_type != expected_type:
            raise RuntimeError(
                f"ONNX input {inp.name!r} has elem_type {elem_type}, expected {expected_type}"
            )
    actual_output_names = tuple(out.name for out in model.graph.output)
    if actual_output_names != OUTPUT_NAMES:
        raise RuntimeError(
            f"ONNX output names mismatch: expected {OUTPUT_NAMES}, got {actual_output_names}"
        )
    out_elem_type = model.graph.output[0].type.tensor_type.elem_type
    if out_elem_type != onnx_module.TensorProto.FLOAT:
        raise RuntimeError(f"ONNX output 'logits' has elem_type {out_elem_type}, expected FLOAT")


def _verify_ort_session_io(session: Any) -> None:
    inputs = session.get_inputs()
    actual_names = tuple(item.name for item in inputs)
    if actual_names != INPUT_NAMES:
        raise RuntimeError(f"ORT input names mismatch: expected {INPUT_NAMES}, got {actual_names}")
    for item in inputs:
        expected_type = _EXPECTED_ORT_INPUT_TYPES[item.name]
        if item.type != expected_type:
            raise RuntimeError(
                f"ORT input {item.name!r} has type {item.type!r}, expected {expected_type!r}"
            )
    outputs = session.get_outputs()
    actual_outputs = tuple(item.name for item in outputs)
    if actual_outputs != OUTPUT_NAMES:
        raise RuntimeError(
            f"ORT output names mismatch: expected {OUTPUT_NAMES}, got {actual_outputs}"
        )
    if outputs[0].type != "tensor(float)":
        raise RuntimeError(
            f"ORT output 'logits' has type {outputs[0].type!r}, expected 'tensor(float)'"
        )


def _make_cpu_session(ort_module: Any, model_path: Path, intra_threads: int = 1) -> Any:
    options = ort_module.SessionOptions()
    options.graph_optimization_level = ort_module.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    return ort_module.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def export_nano_text_onnx(
    scorer: NanoScorer,
    output_path: str | Path,
    *,
    opset_version: int = 17,
    validate_parity: bool = True,
    max_parity_abs_err: float = 1e-4,
) -> dict[str, Any]:
    """Export ``NanoScorer``'s text modality to ONNX opset 17 and check parity."""
    if not isinstance(scorer, NanoScorer):
        raise TypeError(f"expected NanoScorer, got {type(scorer).__name__}")
    if isinstance(opset_version, bool) or not isinstance(opset_version, int) or opset_version < 14:
        raise ValueError("opset_version must be an integer >= 14")
    if (
        isinstance(max_parity_abs_err, bool)
        or not isinstance(max_parity_abs_err, (int, float))
        or not math.isfinite(max_parity_abs_err)
        or max_parity_abs_err <= 0.0
    ):
        raise ValueError("max_parity_abs_err must be a finite positive float")

    onnx = _require_onnx()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    cpu_scorer = copy.deepcopy(scorer).to("cpu").eval()
    for encoder in (
        cpu_scorer.text_context_encoder.encoder,
        cpu_scorer.option_encoder.encoder,
    ):
        if hasattr(encoder, "use_nested_tensor"):
            encoder.use_nested_tensor = False
    wrapper = NanoTextOnnxWrapper(cpu_scorer).eval()

    trace_context_len = min(cpu_scorer.context_tokens, 32)
    trace_option_len = min(cpu_scorer.option_tokens, 16)
    sample_batch = encode_text_guard_batch(
        contexts=(
            "action=click | role=Button | label=Archive Draft | proc=mail",
            "action=type | role=TextField | label=Search | proc=browser",
        ),
        option_rows=(
            DEFAULT_TIER2_OPTIONS,
            DEFAULT_TIER2_OPTIONS[:2],
        ),
        context_tokens=trace_context_len,
        option_tokens=trace_option_len,
    )
    sample_args = tuple(sample_batch[name] for name in INPUT_NAMES)

    export_kwargs: dict[str, Any] = {
        "input_names": list(INPUT_NAMES),
        "output_names": list(OUTPUT_NAMES),
        "dynamic_axes": {
            "context_ids": {0: "batch", 1: "context_len"},
            "context_token_mask": {0: "batch", 1: "context_len"},
            "option_ids": {0: "batch", 1: "num_options", 2: "option_len"},
            "option_token_mask": {0: "batch", 1: "num_options", 2: "option_len"},
            "option_mask": {0: "batch", 1: "num_options"},
            "logits": {0: "batch", 1: "num_options"},
        },
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, sample_args, str(out_file), **export_kwargs)

    _verify_onnx_graph_io(onnx, out_file)

    parity_checked = False
    max_abs_diff: float | None = None
    if validate_parity:
        ort = _optional_onnxruntime()
        if ort is not None:
            session = _make_cpu_session(ort, out_file, intra_threads=1)
            _verify_ort_session_io(session)
            check_batches = [
                sample_batch,
                encode_text_guard_batch(
                    contexts=(
                        "action=click | role=Button | label=Confirm | a11y=[1] Button Confirm",
                    ),
                    option_rows=(DEFAULT_TIER2_OPTIONS,),
                    context_tokens=cpu_scorer.context_tokens,
                    option_tokens=cpu_scorer.option_tokens,
                ),
            ]
            worst_diff = 0.0
            with torch.no_grad():
                for batch in check_batches:
                    pt_logits = cpu_scorer({**batch, "modality": "text"}).cpu().numpy()
                    feed = {name: batch[name].cpu().numpy() for name in INPUT_NAMES}
                    (ort_logits,) = session.run(list(OUTPUT_NAMES), feed)
                    valid_mask = batch["option_mask"].cpu().numpy()
                    if ort_logits.shape != pt_logits.shape:
                        raise RuntimeError(
                            f"ORT logits shape {ort_logits.shape} != PyTorch {pt_logits.shape}"
                        )
                    if not torch.isfinite(torch.from_numpy(ort_logits)).all():
                        raise RuntimeError("ONNX FP32 model emitted non-finite logits")
                    diff = float(abs(ort_logits[valid_mask] - pt_logits[valid_mask]).max())
                    worst_diff = max(worst_diff, diff)
            if worst_diff >= max_parity_abs_err:
                raise RuntimeError(
                    f"ONNX FP32 parity failed: max_abs_diff={worst_diff:.6g} >= "
                    f"{max_parity_abs_err:.6g}"
                )
            parity_checked = True
            max_abs_diff = worst_diff

    return {
        "onnx_path": str(out_file),
        "onnx_sha256": sha256_file(out_file),
        "opset_version": opset_version,
        "input_names": list(INPUT_NAMES),
        "output_names": list(OUTPUT_NAMES),
        "parity_checked": parity_checked,
        "max_abs_diff": max_abs_diff,
        "context_tokens": cpu_scorer.context_tokens,
        "option_tokens": cpu_scorer.option_tokens,
    }


def quantize_onnx_int8(fp32_path: str | Path, int8_path: str | Path) -> Path:
    """Dynamically quantize ``MatMul`` and ``Gemm`` weights to INT8 and smoke-verify logits."""
    ort = _require_onnxruntime()
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise RuntimeError(
            "INT8 quantization requires 'onnxruntime' with quantization support "
            f"(install with `{_INSTALL_HINT}`)"
        ) from exc

    src_path = Path(fp32_path)
    dst_path = Path(int8_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"FP32 ONNX model not found: {src_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    quantize_dynamic(
        model_input=str(src_path),
        model_output=str(dst_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    session = _make_cpu_session(ort, dst_path, intra_threads=1)
    _verify_ort_session_io(session)
    smoke_batch = encode_text_guard_batch(
        contexts=("action=click | role=Button | label=Save Draft",),
        option_rows=(DEFAULT_TIER2_OPTIONS,),
        context_tokens=16,
        option_tokens=12,
    )
    feed = {name: smoke_batch[name].cpu().numpy() for name in INPUT_NAMES}
    (logits,) = session.run(list(OUTPUT_NAMES), feed)
    if logits.shape != (1, len(DEFAULT_TIER2_OPTIONS)):
        raise RuntimeError(f"quantized INT8 model emitted unexpected shape {logits.shape}")
    if not torch.isfinite(torch.from_numpy(logits)).all():
        raise RuntimeError("quantized INT8 model emitted non-finite logits")
    return dst_path


def sha256_file(path: str | Path) -> str:
    """Compute the lowercase 64-character SHA-256 hex digest of a regular file."""
    file_path = Path(path)
    if file_path.is_symlink():
        raise ValueError(f"refusing to hash symlinked artifact: {file_path}")
    if not file_path.is_file():
        raise FileNotFoundError(f"artifact file not found: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _has_control_chars(value: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" for ch in value)


def _validate_manifest_text_field(field: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if len(value) > MAX_TIER2_MANIFEST_TEXT_CHARS:
        raise ValueError(f"{field} exceeds {MAX_TIER2_MANIFEST_TEXT_CHARS} characters")
    if _has_control_chars(value):
        raise ValueError(f"{field} must not contain control characters")


def _validate_relative_manifest_path(field: str, value: Any) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    trimmed = value.strip()
    if not trimmed or trimmed != value:
        raise ValueError(
            f"{field} must be a non-empty relative path without leading/trailing spaces"
        )
    if len(value) > MAX_TIER2_MANIFEST_PATH_CHARS:
        raise ValueError(f"{field} exceeds {MAX_TIER2_MANIFEST_PATH_CHARS} characters")
    if _has_control_chars(value):
        raise ValueError(f"{field} must not contain control characters")
    if value.startswith("/") or value.startswith("\\"):
        raise ValueError(f"{field} must be a relative path, not an absolute path")
    if ":" in value:
        raise ValueError(f"{field} must not contain a drive prefix or colon")
    if value == ".":
        raise ValueError(f"{field} must name a model file, not '.'")
    segments = re.split(r"[/\\]", value)
    if any(segment == "" or segment == ".." for segment in segments):
        raise ValueError(f"{field} must not contain empty segments or '..' path traversal")


def _validate_sha256_hex(field: str, value: Any) -> None:
    if not isinstance(value, str) or not _HEX_RE.fullmatch(value):
        raise ValueError(f"{field} must be exactly 64 hexadecimal characters")


def _validate_bounded_int(field: str, value: Any, lo: int, hi: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{field} must be an integer between {lo} and {hi}")


def _validate_finite_float(field: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field} must be finite")
    return out


def validate_tier2_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate a manifest dict 1:1 against Rust ``Tier2ModelManifest::validate``."""
    keys = set(manifest.keys())
    missing = sorted(TIER2_MANIFEST_FIELDS - keys)
    extra = sorted(keys - TIER2_MANIFEST_FIELDS)
    if missing or extra:
        raise ValueError(f"Tier-2 manifest keys mismatch: missing={missing}, extra={extra}")

    schema_version = manifest["schema_version"]
    if isinstance(schema_version, bool) or schema_version != TIER2_MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"schema_version must equal {TIER2_MANIFEST_SCHEMA_VERSION}")

    _validate_manifest_text_field("model_name", manifest["model_name"])
    _validate_manifest_text_field("model_version", manifest["model_version"])
    _validate_manifest_text_field("license", manifest["license"])
    _validate_relative_manifest_path("onnx_path", manifest["onnx_path"])
    _validate_sha256_hex("onnx_sha256", manifest["onnx_sha256"])
    _validate_manifest_text_field("runtime_library_version", manifest["runtime_library_version"])
    _validate_sha256_hex("runtime_library_sha256", manifest["runtime_library_sha256"])
    _validate_bounded_int("intra_threads", manifest["intra_threads"], 1, MAX_TIER2_INTRA_THREADS)

    temperature = _validate_finite_float("temperature", manifest["temperature"])
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly greater than 0.0")

    low_risk = _validate_finite_float("low_risk_threshold", manifest["low_risk_threshold"])
    if not 0.0 < low_risk < 1.0:
        raise ValueError("low_risk_threshold must lie strictly within (0.0, 1.0)")

    min_conf = _validate_finite_float("min_confidence", manifest["min_confidence"])
    if not 0.0 < min_conf <= 1.0:
        raise ValueError("min_confidence must lie within (0.0, 1.0]")

    entropy_thresh = _validate_finite_float(
        "abstention_entropy_threshold", manifest["abstention_entropy_threshold"]
    )
    if entropy_thresh <= 0.0:
        raise ValueError("abstention_entropy_threshold must be strictly greater than 0.0")

    _validate_bounded_int("max_seq_bytes", manifest["max_seq_bytes"], 1, MAX_TIER2_MAX_SEQ_BYTES)
    _validate_bounded_int(
        "max_option_bytes", manifest["max_option_bytes"], 1, MAX_TIER2_MAX_OPTION_BYTES
    )


def _resolve_manifest_onnx_relpath(
    manifest_file: Path,
    onnx_file: Path,
    onnx_relative_path: str | None,
) -> str:
    if onnx_relative_path is not None:
        _validate_relative_manifest_path("onnx_path", onnx_relative_path)
        return onnx_relative_path.replace("\\", "/")

    raw_str = str(onnx_file)
    if not onnx_file.is_absolute():
        if ".." in onnx_file.parts:
            raise ValueError("onnx_path must not contain '..' path traversal")
        candidate = onnx_file
        if not candidate.is_file():
            candidate = manifest_file.parent / onnx_file
        if candidate.is_file():
            try:
                rel = candidate.resolve().relative_to(manifest_file.parent.resolve())
                return rel.as_posix()
            except ValueError as exc:
                raise ValueError("onnx_path must reside inside the manifest directory") from exc
        _validate_relative_manifest_path("onnx_path", raw_str)
        return raw_str.replace("\\", "/")

    try:
        rel = onnx_file.resolve().relative_to(manifest_file.parent.resolve())
    except ValueError as exc:
        raise ValueError("onnx_path must reside inside the manifest directory") from exc
    return rel.as_posix()


def write_tier2_manifest(
    manifest_path: str | Path,
    *,
    onnx_path: str | Path,
    model_name: str = "cua-s1-nano-guard",
    model_version: str = "0.1.0",
    license: str = "Apache-2.0",
    runtime_library_version: str = "1.22.0",
    runtime_library_sha256: str | None = None,
    ort_library_path: str | Path | None = None,
    intra_threads: int = DEFAULT_TIER2_INTRA_THREADS,
    temperature: float = DEFAULT_TIER2_TEMPERATURE,
    low_risk_threshold: float = DEFAULT_TIER2_LOW_RISK_THRESHOLD,
    min_confidence: float = DEFAULT_TIER2_MIN_CONFIDENCE,
    abstention_entropy_threshold: float = DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD,
    max_seq_bytes: int = DEFAULT_TIER2_MAX_SEQ_BYTES,
    max_option_bytes: int = DEFAULT_TIER2_MAX_OPTION_BYTES,
    onnx_relative_path: str | None = None,
) -> dict[str, Any]:
    """Write a strict 15-field ``tier2-manifest.json`` matching Rust ``Tier2ModelManifest``."""
    manifest_file = Path(manifest_path)
    onnx_file = Path(onnx_path)
    if ".." in onnx_file.parts:
        raise ValueError("onnx_path must not contain '..' path traversal")
    if not onnx_file.is_absolute() and not onnx_file.exists():
        candidate = manifest_file.parent / onnx_file
        if candidate.exists():
            onnx_file = candidate

    rel_onnx_path = _resolve_manifest_onnx_relpath(manifest_file, onnx_file, onnx_relative_path)
    onnx_digest = sha256_file(onnx_file)

    if ort_library_path is not None:
        computed_rt_sha = sha256_file(ort_library_path)
        if runtime_library_sha256 is not None and runtime_library_sha256.lower() != computed_rt_sha:
            raise ValueError("runtime_library_sha256 does not match the digest of ort_library_path")
        rt_digest = computed_rt_sha
    elif runtime_library_sha256 is not None:
        _validate_sha256_hex("runtime_library_sha256", runtime_library_sha256)
        rt_digest = runtime_library_sha256.lower()
    else:
        raise ValueError("either ort_library_path or runtime_library_sha256 must be provided")

    manifest: dict[str, Any] = {
        "schema_version": TIER2_MANIFEST_SCHEMA_VERSION,
        "model_name": model_name,
        "model_version": model_version,
        "license": license,
        "onnx_path": rel_onnx_path,
        "onnx_sha256": onnx_digest,
        "runtime_library_version": runtime_library_version,
        "runtime_library_sha256": rt_digest,
        "intra_threads": intra_threads,
        "temperature": float(temperature),
        "low_risk_threshold": float(low_risk_threshold),
        "min_confidence": float(min_confidence),
        "abstention_entropy_threshold": float(abstention_entropy_threshold),
        "max_seq_bytes": max_seq_bytes,
        "max_option_bytes": max_option_bytes,
    }
    validate_tier2_manifest(manifest)

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(manifest, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{manifest_file.name}.",
        suffix=".tmp",
        dir=manifest_file.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(encoded, encoding="utf-8")
        os.replace(tmp_path, manifest_file)
    finally:
        tmp_path.unlink(missing_ok=True)
    return manifest
