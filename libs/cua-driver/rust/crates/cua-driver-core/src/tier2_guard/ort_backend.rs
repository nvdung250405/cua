// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Dynamic ONNX Runtime (`ort = "=2.0.0-rc.10"`, `load-dynamic`) classifier
//! for Phase 2B Tier-2 (`CUA-S1-Nano`) text-only semantic guardrails.
//!
//! Security & licensing invariants:
//! - Pure MIT (`ADR-001` / `FF-1`): zero dependency on `cua-perception`.
//! - Zero network I/O: verifies local manifest contract, regular non-symlink
//!   paths, SHA-256 digests (with in-memory re-verification before
//!   `commit_from_memory` to prevent TOCTOU), and `OrtGetApiBase()->GetVersionString()`
//!   before creating any ONNX Runtime session.
//! - Any mismatch or runtime failure returns `Err(Tier2Error::Unavailable(_))`
//!   so callers fail closed to `ReviewPause` without panicking.

use super::{
    constant_time_hex_eq, sha256_bytes_hex, Tier2Classifier, Tier2Error, Tier2EvaluationParams,
    Tier2Input, ValidatedTier2Manifest,
};
use libloading::Library;
use ort::{
    session::{builder::GraphOptimizationLevel, Session, SessionInputValue},
    tensor::TensorElementType,
    value::{Tensor, ValueType},
};
use std::ffi::{c_void, CStr};
use std::fs;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

const INPUT_CONTEXT_IDS: &str = "context_ids";
const INPUT_CONTEXT_TOKEN_MASK: &str = "context_token_mask";
const INPUT_OPTION_IDS: &str = "option_ids";
const INPUT_OPTION_TOKEN_MASK: &str = "option_token_mask";
const INPUT_OPTION_MASK: &str = "option_mask";
const OUTPUT_LOGITS: &str = "logits";

static ORT_RUNTIME_INIT: OnceLock<Result<PathBuf, String>> = OnceLock::new();

#[repr(C)]
struct OrtApiBase {
    _get_api: unsafe extern "C" fn(u32) -> *const c_void,
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

/// ONNX Runtime-backed Tier-2 semantic classifier for `cua_s1.nano` text inputs.
pub struct OrtTier2Classifier {
    validated: ValidatedTier2Manifest,
    session: Mutex<Session>,
}

impl OrtTier2Classifier {
    /// Validate local manifest/SHA-256 digests, verify the pinned
    /// `libonnxruntime` ABI version string, initialize ORT dynamically (at most
    /// once per process), and commit the verified `.onnx` bytes from memory.
    pub fn load(manifest_path: &Path, ort_library_path: &Path) -> Result<Self, Tier2Error> {
        let validated = ValidatedTier2Manifest::load(manifest_path, Some(ort_library_path))?;

        // Read the `.onnx` artifact once into memory and re-check its SHA-256
        // on the exact buffer handed to `commit_from_memory` (eliminates TOCTOU).
        let onnx_bytes = fs::read(&validated.onnx_path).map_err(|source| Tier2Error::Io {
            path: validated.onnx_path.clone(),
            source,
        })?;
        let buffer_sha256 = sha256_bytes_hex(&onnx_bytes);
        if !constant_time_hex_eq(&validated.manifest.onnx_sha256, &buffer_sha256) {
            return Err(Tier2Error::Sha256Mismatch {
                artifact: "onnx_model",
                expected: validated.manifest.onnx_sha256.to_ascii_lowercase(),
                actual: buffer_sha256,
            });
        }

        let actual_version = read_ort_runtime_version(ort_library_path)?;
        if actual_version != validated.manifest.runtime_library_version {
            return Err(Tier2Error::Unavailable(format!(
                "manifest declares ONNX Runtime {}, but library reports {actual_version}",
                validated.manifest.runtime_library_version
            )));
        }

        ensure_ort_initialized(ort_library_path)?;

        let session = Session::builder()
            .and_then(|builder| builder.with_optimization_level(GraphOptimizationLevel::Level3))
            .and_then(|builder| builder.with_intra_threads(validated.manifest.intra_threads))
            .and_then(|builder| builder.with_inter_threads(1))
            .and_then(|builder| builder.with_memory_pattern(false))
            .and_then(|builder| builder.commit_from_memory(&onnx_bytes))
            .map_err(|err| {
                Tier2Error::Unavailable(format!("failed to load Tier-2 ONNX session: {err}"))
            })?;

        verify_nano_io(&session)?;

        Ok(Self {
            validated,
            session: Mutex::new(session),
        })
    }

    /// Derive bounded evaluation parameters from the verified manifest.
    pub fn evaluation_params(&self, timeout: Duration) -> Tier2EvaluationParams {
        self.validated.evaluation_params(timeout)
    }

    /// Return the verified manifest metadata backing this classifier.
    pub fn validated_manifest(&self) -> &ValidatedTier2Manifest {
        &self.validated
    }
}

impl Tier2Classifier for OrtTier2Classifier {
    fn classify(&self, input: &Tier2Input) -> Result<Vec<f32>, Tier2Error> {
        if input.options.len() < 2 {
            return Err(Tier2Error::InvalidLogits {
                reason: "at least 2 options are required",
            });
        }

        let encoded = input.encode_tensors(
            self.validated.manifest.max_seq_bytes,
            self.validated.manifest.max_option_bytes,
        );

        let context_ids = Tensor::from_array((
            [1usize, encoded.context_len],
            encoded.context_ids.into_boxed_slice(),
        ))
        .map_err(|err| Tier2Error::InferenceFailed(err.to_string()))?;
        let context_token_mask = Tensor::from_array((
            [1usize, encoded.context_len],
            encoded.context_token_mask.into_boxed_slice(),
        ))
        .map_err(|err| Tier2Error::InferenceFailed(err.to_string()))?;
        let option_ids = Tensor::from_array((
            [1usize, encoded.num_options, encoded.option_len],
            encoded.option_ids.into_boxed_slice(),
        ))
        .map_err(|err| Tier2Error::InferenceFailed(err.to_string()))?;
        let option_token_mask = Tensor::from_array((
            [1usize, encoded.num_options, encoded.option_len],
            encoded.option_token_mask.into_boxed_slice(),
        ))
        .map_err(|err| Tier2Error::InferenceFailed(err.to_string()))?;
        let option_mask = Tensor::from_array((
            [1usize, encoded.num_options],
            encoded.option_mask.into_boxed_slice(),
        ))
        .map_err(|err| Tier2Error::InferenceFailed(err.to_string()))?;

        let inputs: Vec<(&'static str, SessionInputValue<'_>)> = vec![
            (INPUT_CONTEXT_IDS, context_ids.into()),
            (INPUT_CONTEXT_TOKEN_MASK, context_token_mask.into()),
            (INPUT_OPTION_IDS, option_ids.into()),
            (INPUT_OPTION_TOKEN_MASK, option_token_mask.into()),
            (INPUT_OPTION_MASK, option_mask.into()),
        ];

        let mut session = self.session.lock().map_err(|_| {
            Tier2Error::InferenceFailed("Tier-2 ONNX session lock was poisoned".to_owned())
        })?;
        let outputs = session
            .run(inputs)
            .map_err(|err| Tier2Error::InferenceFailed(err.to_string()))?;
        let output = outputs.get(OUTPUT_LOGITS).ok_or(Tier2Error::InvalidLogits {
            reason: "ONNX session omitted `logits` output",
        })?;
        let (shape, data) = output
            .try_extract_tensor::<f32>()
            .map_err(|err| Tier2Error::InferenceFailed(err.to_string()))?;
        if shape.len() != 2 || shape[0] != 1 {
            return Err(Tier2Error::InvalidLogits {
                reason: "ONNX `logits` output must have shape [1, N]",
            });
        }
        if data.len() < 2 || data.len() != encoded.num_options {
            return Err(Tier2Error::InvalidLogits {
                reason: "ONNX `logits` output count did not match options",
            });
        }
        if data.iter().any(|value| !value.is_finite()) {
            return Err(Tier2Error::InvalidLogits {
                reason: "ONNX `logits` output contained non-finite values",
            });
        }
        Ok(data.to_vec())
    }
}

fn ensure_ort_initialized(ort_library_path: &Path) -> Result<(), Tier2Error> {
    let canonical =
        fs::canonicalize(ort_library_path).unwrap_or_else(|_| ort_library_path.to_path_buf());
    let init = ORT_RUNTIME_INIT.get_or_init(|| {
        ort::init_from(canonical.to_string_lossy())
            .with_name("cua-tier2-guard")
            .with_telemetry(false)
            .commit()
            .map(|_| canonical.clone())
            .map_err(|err| err.to_string())
    });
    match init {
        Ok(loaded_path) if loaded_path == &canonical => Ok(()),
        Ok(loaded_path) => Err(Tier2Error::Unavailable(format!(
            "ONNX Runtime already initialized from `{}`; cannot re-initialize with `{}`",
            loaded_path.display(),
            canonical.display()
        ))),
        Err(err) => Err(Tier2Error::Unavailable(format!(
            "ONNX Runtime initialization failed: {err}"
        ))),
    }
}

fn read_ort_runtime_version(path: &Path) -> Result<String, Tier2Error> {
    // SAFETY: `path` was verified as a regular non-symlink file matching the
    // manifest's pinned SHA-256 digest before this call. `OrtGetApiBase` is the
    // stable ONNX Runtime C ABI entry point and the library remains open while
    // `get_version_string` is copied into an owned `String`.
    unsafe {
        let library = Library::new(path).map_err(|err| {
            Tier2Error::Unavailable(format!("failed to open ONNX Runtime library: {err}"))
        })?;
        let get_api_base: libloading::Symbol<'_, unsafe extern "C" fn() -> *const OrtApiBase> =
            library.get(b"OrtGetApiBase\0").map_err(|err| {
                Tier2Error::Unavailable(format!(
                    "ONNX Runtime library missing OrtGetApiBase symbol: {err}"
                ))
            })?;
        let api_base = get_api_base();
        if api_base.is_null() {
            return Err(Tier2Error::Unavailable(
                "OrtGetApiBase returned null".to_owned(),
            ));
        }
        let version = ((*api_base).get_version_string)();
        if version.is_null() {
            return Err(Tier2Error::Unavailable(
                "ONNX Runtime GetVersionString returned null".to_owned(),
            ));
        }
        CStr::from_ptr(version)
            .to_str()
            .map(str::to_owned)
            .map_err(|err| {
                Tier2Error::Unavailable(format!("ONNX Runtime version string invalid UTF-8: {err}"))
            })
    }
}

fn verify_nano_io(session: &Session) -> Result<(), Tier2Error> {
    const EXPECTED_INPUTS: [(&str, TensorElementType, usize); 5] = [
        (INPUT_CONTEXT_IDS, TensorElementType::Int64, 2),
        (INPUT_CONTEXT_TOKEN_MASK, TensorElementType::Bool, 2),
        (INPUT_OPTION_IDS, TensorElementType::Int64, 3),
        (INPUT_OPTION_TOKEN_MASK, TensorElementType::Bool, 3),
        (INPUT_OPTION_MASK, TensorElementType::Bool, 2),
    ];

    if session.inputs.len() != EXPECTED_INPUTS.len() {
        return Err(Tier2Error::Unavailable(format!(
            "Tier-2 ONNX model must expose exactly {} inputs, found {}",
            EXPECTED_INPUTS.len(),
            session.inputs.len()
        )));
    }

    for (name, expected_ty, expected_rank) in EXPECTED_INPUTS {
        let input = session
            .inputs
            .iter()
            .find(|candidate| candidate.name == name)
            .ok_or_else(|| {
                Tier2Error::Unavailable(format!("Tier-2 ONNX model is missing input `{name}`"))
            })?;
        verify_tensor_spec("input", name, &input.input_type, expected_ty, expected_rank)?;
    }

    let output = session
        .outputs
        .iter()
        .find(|candidate| candidate.name == OUTPUT_LOGITS)
        .ok_or_else(|| {
            Tier2Error::Unavailable(format!(
                "Tier-2 ONNX model is missing output `{OUTPUT_LOGITS}`"
            ))
        })?;
    verify_tensor_spec(
        "output",
        OUTPUT_LOGITS,
        &output.output_type,
        TensorElementType::Float32,
        2,
    )?;
    if let ValueType::Tensor { shape, .. } = &output.output_type {
        let classes = shape[1];
        if (0..2).contains(&classes) {
            return Err(Tier2Error::Unavailable(format!(
                "Tier-2 ONNX output `{OUTPUT_LOGITS}` has static class dimension {classes}; at least 2 required"
            )));
        }
    }

    Ok(())
}

fn verify_tensor_spec(
    direction: &'static str,
    name: &'static str,
    value_type: &ValueType,
    expected_ty: TensorElementType,
    expected_rank: usize,
) -> Result<(), Tier2Error> {
    match value_type {
        ValueType::Tensor { ty, shape, .. }
            if *ty == expected_ty && shape.len() == expected_rank =>
        {
            if shape[0] >= 0 && shape[0] != 1 {
                return Err(Tier2Error::Unavailable(format!(
                    "Tier-2 ONNX {direction} `{name}` has static batch dimension {}; expected dynamic or 1",
                    shape[0]
                )));
            }
            Ok(())
        }
        other => Err(Tier2Error::Unavailable(format!(
            "Tier-2 ONNX {direction} `{name}` must be a rank-{expected_rank} {expected_ty:?} tensor, got {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::sha256_file_hex;
    use cua_driver_contract::{
        Tier2ModelManifest, DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD,
        DEFAULT_TIER2_INTRA_THREADS, DEFAULT_TIER2_LOW_RISK_THRESHOLD,
        DEFAULT_TIER2_MAX_OPTION_BYTES, DEFAULT_TIER2_MAX_SEQ_BYTES, DEFAULT_TIER2_MIN_CONFIDENCE,
        DEFAULT_TIER2_TEMPERATURE, TIER2_MANIFEST_SCHEMA_VERSION,
    };

    fn write_manifest(dir: &Path, onnx_sha256: &str, rt_sha256: &str) -> PathBuf {
        let manifest = Tier2ModelManifest {
            schema_version: TIER2_MANIFEST_SCHEMA_VERSION,
            model_name: "cua-s1-nano-guard".to_owned(),
            model_version: "0.1.0-int8".to_owned(),
            license: "Apache-2.0".to_owned(),
            onnx_path: "nano_int8.onnx".to_owned(),
            onnx_sha256: onnx_sha256.to_owned(),
            runtime_library_version: "1.22.0".to_owned(),
            runtime_library_sha256: rt_sha256.to_owned(),
            intra_threads: DEFAULT_TIER2_INTRA_THREADS,
            temperature: DEFAULT_TIER2_TEMPERATURE,
            low_risk_threshold: DEFAULT_TIER2_LOW_RISK_THRESHOLD,
            min_confidence: DEFAULT_TIER2_MIN_CONFIDENCE,
            abstention_entropy_threshold: DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD,
            max_seq_bytes: DEFAULT_TIER2_MAX_SEQ_BYTES,
            max_option_bytes: DEFAULT_TIER2_MAX_OPTION_BYTES,
        };
        let path = dir.join("tier2-manifest.json");
        fs::write(&path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
        path
    }

    #[test]
    fn ort_classifier_load_fails_closed_on_missing_or_tampered_artifacts_without_network() {
        let dir = tempfile::tempdir().unwrap();
        let missing_manifest = dir.path().join("absent-manifest.json");
        let missing_ort = dir.path().join("absent-ort.so");
        assert!(matches!(
            OrtTier2Classifier::load(&missing_manifest, &missing_ort),
            Err(Tier2Error::Io { .. })
        ));

        let onnx_file = dir.path().join("nano_int8.onnx");
        let rt_file = dir.path().join("libonnxruntime.bin");
        fs::write(&onnx_file, b"not-a-real-onnx-file").unwrap();
        fs::write(&rt_file, b"not-a-real-shared-library").unwrap();
        let onnx_hash = sha256_file_hex(&onnx_file).unwrap();
        let rt_hash = sha256_file_hex(&rt_file).unwrap();

        let bad_onnx_manifest = write_manifest(dir.path(), &"a".repeat(64), &rt_hash);
        assert!(matches!(
            OrtTier2Classifier::load(&bad_onnx_manifest, &rt_file),
            Err(Tier2Error::Sha256Mismatch {
                artifact: "onnx_model",
                ..
            })
        ));

        let bad_rt_manifest = write_manifest(dir.path(), &onnx_hash, &"b".repeat(64));
        assert!(matches!(
            OrtTier2Classifier::load(&bad_rt_manifest, &rt_file),
            Err(Tier2Error::Sha256Mismatch {
                artifact: "runtime_library",
                ..
            })
        ));

        // Even with matching SHA-256 digests, an invalid non-library file fails
        // cleanly with `Unavailable` (no panic, no network download).
        let valid_manifest = write_manifest(dir.path(), &onnx_hash, &rt_hash);
        assert!(matches!(
            OrtTier2Classifier::load(&valid_manifest, &rt_file),
            Err(Tier2Error::Unavailable(_))
        ));
    }
}
