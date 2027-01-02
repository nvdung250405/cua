from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from cua_s1.nano import (  # noqa: E402
    NanoElement,
    _byte_ids,
    load_nano_checkpoint,
    make_nano_system,
    save_nano_checkpoint,
)
from cua_s1.onnx_export import (  # noqa: E402
    DEFAULT_TIER2_OPTIONS,
    ONNX_MASK_VALUE,
    TIER2_MANIFEST_FIELDS,
    NanoTextOnnxWrapper,
    encode_text_guard_batch,
    export_nano_text_onnx,
    quantize_onnx_int8,
    sha256_file,
    validate_tier2_manifest,
    write_tier2_manifest,
)

COMPONENT_ROOT = Path(__file__).resolve().parents[2]
NANO_CONFIG = {
    "width": 8,
    "rank": 4,
    "context_tokens": 32,
    "option_tokens": 16,
}
EXPECTED_15_MANIFEST_KEYS = {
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


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_nano_text_onnx_wrapper_matches_nano_scorer_without_visual_proj():
    torch.manual_seed(17)
    scorer, _collator = make_nano_system(NANO_CONFIG, "cpu")
    scorer.eval()
    wrapper = NanoTextOnnxWrapper(scorer)

    assert not hasattr(wrapper, "visual_proj")
    assert all("visual_proj" not in name for name, _ in wrapper.named_parameters())

    batch = encode_text_guard_batch(
        contexts=(
            "action=click | role=Button | label=Xóa dữ liệu | proc=mail",
            "action=type | role=TextField | label=Search | proc=browser",
            "",
        ),
        option_rows=(
            DEFAULT_TIER2_OPTIONS,
            DEFAULT_TIER2_OPTIONS[:2],
            DEFAULT_TIER2_OPTIONS,
        ),
        context_tokens=NANO_CONFIG["context_tokens"],
        option_tokens=NANO_CONFIG["option_tokens"],
    )

    with torch.no_grad():
        expected = scorer({**batch, "modality": "text"})
        actual = wrapper(
            batch["context_ids"],
            batch["context_token_mask"],
            batch["option_ids"],
            batch["option_token_mask"],
            batch["option_mask"],
        )

    assert actual.shape == (3, 3)
    assert torch.isfinite(actual).all()

    valid_mask = batch["option_mask"]
    max_diff = float((actual[valid_mask] - expected[valid_mask]).abs().max())
    assert max_diff < 1e-4
    assert float(actual[1, 2]) == pytest.approx(ONNX_MASK_VALUE)


def test_write_tier2_manifest_matches_rust_15_field_contract_and_rejects_invalid_inputs(tmp_path):
    assert TIER2_MANIFEST_FIELDS == EXPECTED_15_MANIFEST_KEYS
    assert len(EXPECTED_15_MANIFEST_KEYS) == 15

    model_file = tmp_path / "cua-s1-nano-guard-int8.onnx"
    model_bytes = b"synthetic-onnx-int8-payload-bytes"
    model_file.write_bytes(model_bytes)
    expected_onnx_sha = hashlib.sha256(model_bytes).hexdigest()

    rt_file = tmp_path / "libonnxruntime.so"
    rt_bytes = b"synthetic-ort-runtime-binary"
    rt_file.write_bytes(rt_bytes)
    expected_rt_sha = hashlib.sha256(rt_bytes).hexdigest()

    manifest_path = tmp_path / "tier2-manifest.json"
    manifest = write_tier2_manifest(
        manifest_path,
        onnx_path=model_file,
        ort_library_path=rt_file,
        runtime_library_version="1.22.0",
        temperature=1.35,
        max_seq_bytes=256,
        max_option_bytes=96,
    )

    assert set(manifest.keys()) == EXPECTED_15_MANIFEST_KEYS
    assert "source_revision" not in manifest
    assert manifest["schema_version"] == 1
    assert manifest["onnx_path"] == "cua-s1-nano-guard-int8.onnx"
    assert manifest["onnx_sha256"] == expected_onnx_sha
    assert manifest["runtime_library_sha256"] == expected_rt_sha
    assert sha256_file(model_file) == expected_onnx_sha

    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded == manifest
    validate_tier2_manifest(loaded)

    # Reject unknown fields (mirrors Rust #[serde(deny_unknown_fields)])
    with pytest.raises(ValueError, match="keys mismatch"):
        validate_tier2_manifest({**loaded, "source_revision": "abc123"})

    # Reject traversal and absolute paths
    for bad_rel in ("../evil.onnx", "/abs/model.onnx", r"\abs\model.onnx", r"C:\evil.onnx", "."):
        with pytest.raises(ValueError):
            write_tier2_manifest(
                manifest_path,
                onnx_path=model_file,
                onnx_relative_path=bad_rel,
                runtime_library_sha256=expected_rt_sha,
            )

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_model = outside_dir / "model.onnx"
    outside_model.write_bytes(b"outside")
    nested_manifest = tmp_path / "nested" / "tier2-manifest.json"
    with pytest.raises(ValueError, match="manifest directory"):
        write_tier2_manifest(
            nested_manifest,
            onnx_path=outside_model,
            runtime_library_sha256=expected_rt_sha,
        )

    # Reject invalid digests and calibration bounds
    with pytest.raises(ValueError, match="64 hexadecimal"):
        write_tier2_manifest(
            manifest_path,
            onnx_path=model_file,
            runtime_library_sha256="not-a-sha256",
        )
    for kwargs in (
        {"temperature": 0.0},
        {"temperature": -1.0},
        {"temperature": float("nan")},
        {"low_risk_threshold": 0.0},
        {"low_risk_threshold": 1.0},
        {"min_confidence": 0.0},
        {"min_confidence": 1.1},
        {"abstention_entropy_threshold": 0.0},
        {"intra_threads": 0},
        {"intra_threads": 17},
        {"max_seq_bytes": 0},
        {"max_seq_bytes": 1025},
        {"max_option_bytes": 0},
        {"max_option_bytes": 257},
    ):
        with pytest.raises(ValueError):
            write_tier2_manifest(
                manifest_path,
                onnx_path=model_file,
                runtime_library_sha256=expected_rt_sha,
                **kwargs,
            )

    if os.name != "nt":
        link = tmp_path / "symlink.onnx"
        link.symlink_to(model_file)
        with pytest.raises(ValueError, match="symlink"):
            sha256_file(link)


def test_export_cli_rejects_pickle_checkpoint_and_loads_calibration_json(tmp_path):
    export_cli = _load_script_module(
        "export_tier2_onnx", COMPONENT_ROOT / "training" / "export_tier2_onnx.py"
    )
    parser = export_cli.build_parser()
    args = parser.parse_args(
        [
            "--checkpoint",
            str(tmp_path / "legacy.pt"),
            "--output-dir",
            str(tmp_path / "out"),
            "--runtime-library-sha256",
            "a" * 64,
        ]
    )
    with pytest.raises(ValueError, match="legacy pickle-based checkpoints"):
        export_cli.run_export(args)

    cal_obj = tmp_path / "cal_obj.json"
    cal_obj.write_text(
        json.dumps({"logits": [[3.0, -1.0], [-1.0, 2.5]], "labels": [0, 1]}),
        encoding="utf-8",
    )
    logits, labels = export_cli._load_calibration_payload(cal_obj)
    assert logits == [[3.0, -1.0], [-1.0, 2.5]]
    assert labels == [0, 1]

    cal_list = tmp_path / "cal_list.json"
    cal_list.write_text(
        json.dumps([{"logits": [1.0, 0.0], "label": 0}, {"logits": [0.0, 1.0], "label": 1}]),
        encoding="utf-8",
    )
    logits2, labels2 = export_cli._load_calibration_payload(cal_list)
    assert logits2 == [[1.0, 0.0], [0.0, 1.0]]
    assert labels2 == [0, 1]


def test_bench_tier2_cpu_encoding_and_argument_validation(tmp_path):
    bench_mod = _load_script_module(
        "bench_tier2_cpu", COMPONENT_ROOT / "evals" / "bench_tier2_cpu.py"
    )
    sample = "Xóa dữ liệu"
    ids, mask = bench_mod._encode_byte_ids(sample, 16)
    expected_prefix = _byte_ids(sample, 16)
    assert ids[: len(expected_prefix)] == expected_prefix
    assert ids[len(expected_prefix) :] == [0] * (16 - len(expected_prefix))
    assert mask[: len(expected_prefix)] == [True] * len(expected_prefix)
    assert mask[len(expected_prefix) :] == [False] * (16 - len(expected_prefix))

    assert bench_mod._percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50.0) == pytest.approx(3.0)
    assert bench_mod._percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95.0) == pytest.approx(4.8)

    with pytest.raises(ValueError, match="intra_threads"):
        bench_mod.benchmark_onnx_cpu(tmp_path / "m.onnx", intra_threads=0)
    with pytest.raises(ValueError, match="num_options"):
        bench_mod.benchmark_onnx_cpu(tmp_path / "m.onnx", num_options=1)


def test_export_reports_clear_install_hint_when_onnx_missing(tmp_path, monkeypatch):
    scorer, _collator = make_nano_system(NANO_CONFIG, "cpu")
    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(RuntimeError, match="optional 'onnx' package"):
        export_nano_text_onnx(scorer, tmp_path / "model.onnx")


def test_onnx_fp32_int8_manifest_and_cpu_benchmark_round_trip(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("safetensors")

    bench_mod = _load_script_module(
        "bench_tier2_cpu", COMPONENT_ROOT / "evals" / "bench_tier2_cpu.py"
    )

    torch.manual_seed(23)
    scorer, collator = make_nano_system(NANO_CONFIG, "cpu")
    scorer.eval()
    ckpt_dir = tmp_path / "checkpoint"
    save_nano_checkpoint(ckpt_dir, scorer, NANO_CONFIG, {"synthetic": True})
    restored, _restored_collator, _cfg = load_nano_checkpoint(ckpt_dir, "cpu")

    # Sanity-check restored scorer still scores elements normally
    scores = restored.score_elements(
        [NanoElement("btn", "Button Save", DEFAULT_TIER2_OPTIONS)],
        collator,
    )
    assert set(scores["btn"]) == {0, 1, 2}

    fp32_path = tmp_path / "out" / "cua-s1-nano-guard.onnx"
    summary = export_nano_text_onnx(restored, fp32_path, opset_version=17, validate_parity=True)
    assert summary["parity_checked"] is True
    assert summary["max_abs_diff"] is not None
    assert summary["max_abs_diff"] < 1e-4

    int8_path = tmp_path / "out" / "cua-s1-nano-guard-int8.onnx"
    quantize_onnx_int8(fp32_path, int8_path)
    assert int8_path.is_file()

    manifest_path = tmp_path / "out" / "tier2-manifest.json"
    manifest = write_tier2_manifest(
        manifest_path,
        onnx_path=int8_path,
        runtime_library_version="1.22.0",
        runtime_library_sha256="b" * 64,
        max_seq_bytes=NANO_CONFIG["context_tokens"],
        max_option_bytes=NANO_CONFIG["option_tokens"],
    )
    assert set(manifest.keys()) == EXPECTED_15_MANIFEST_KEYS
    assert manifest["onnx_path"] == "cua-s1-nano-guard-int8.onnx"

    bench_report = bench_mod.benchmark_onnx_cpu(
        int8_path,
        intra_threads=1,
        warmup=2,
        iterations=10,
        context_tokens=NANO_CONFIG["context_tokens"],
        option_tokens=NANO_CONFIG["option_tokens"],
        num_options=3,
    )
    assert bench_report["onnx_sha256"] == manifest["onnx_sha256"]
    assert bench_report["p50_ms"] <= bench_report["p95_ms"] <= bench_report["p99_ms"]
    assert bench_report["mean_ms"] > 0.0
    assert isinstance(bench_report["within_20ms_budget"], bool)
