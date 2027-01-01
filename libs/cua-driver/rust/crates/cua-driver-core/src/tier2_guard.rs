// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Pure-MIT Phase 2B Tier-2 (`CUA-S1-Nano`) guardrail core:
//! - UTF-8 byte encoder matching `cua_s1.nano._byte_ids` bit-for-bit (`byte + 1`, pad `0`).
//! - Local SHA-256 manifest verifier rejecting symlinks and path traversal (0 network I/O).
//! - Pluggable [`Tier2Classifier`] trait and dedicated OS-thread [`Tier2GuardWorkerPool`]
//!   enforcing a hard timeout (default `20 ms`, bounded `1..=100 ms`) outside the Tokio runtime.
//! - ADR-002 decision combiner ([`combine_tier1_and_tier2`]) guaranteeing fail-closed execution
//!   and monotonic protection of Tier-1 `IrreversibleWrite` gates.

use crate::live_telemetry::{GuardTierInvoked, RiskTier};
use crate::policy_guard::{ActionContext, GuardDisposition, Tier1Evaluation};
use cua_driver_contract::{
    CopilotContractError, Tier2DecisionKind, Tier2Mode, Tier2ModelManifest, Tier2Score,
    Tier2ShadowObservation, DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD,
    DEFAULT_TIER2_LOW_RISK_THRESHOLD, DEFAULT_TIER2_MIN_CONFIDENCE, DEFAULT_TIER2_TEMPERATURE,
    DEFAULT_TIER2_TIMEOUT_MS, MAX_TIER2_MAX_OPTION_BYTES, MAX_TIER2_MAX_SEQ_BYTES,
    MAX_TIER2_TIMEOUT_MS, MIN_TIER2_TIMEOUT_MS,
};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs;
use std::io::Read;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(feature = "tier2-onnx")]
mod ort_backend;
#[cfg(feature = "tier2-onnx")]
pub use ort_backend::OrtTier2Classifier;

/// Environment variable selecting the Tier-2 guardrail mode (`off` | `shadow` | `enforce`).
pub const GUARD_TIER2_MODE_ENV: &str = "CUA_DRIVER_GUARD_TIER2_MODE";
/// Environment variable specifying the local `tier2-manifest.json` path.
pub const GUARD_TIER2_MODEL_ENV: &str = "CUA_DRIVER_GUARD_TIER2_MODEL";
/// Environment variable specifying the local `libonnxruntime` dynamic library path.
pub const GUARD_TIER2_ORT_LIB_ENV: &str = "CUA_DRIVER_GUARD_TIER2_ORT_LIB";

/// Canonical closed option strings matching the `cua_s1.nano` safety-gate head.
pub const TIER2_OPTION_ALLOW: &str = "allow";
pub const TIER2_OPTION_REVIEW: &str = "review_pause";
pub const TIER2_OPTION_ABSTAIN: &str = "abstain";

/// Default and upper bounds for the dedicated Tier-2 OS worker pool.
pub const DEFAULT_TIER2_WORKER_THREADS: usize = 1;
pub const MAX_TIER2_WORKER_THREADS: usize = 4;
pub const DEFAULT_TIER2_QUEUE_CAPACITY: usize = 4;
pub const MAX_TIER2_QUEUE_CAPACITY: usize = 32;

const MAX_MANIFEST_FILE_BYTES: u64 = 256 * 1024;

/// Parse a CLI or environment Tier-2 guardrail mode (`off`, `shadow`, or `enforce`).
pub fn parse_tier2_mode(raw: &str) -> Result<Tier2Mode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(Tier2Mode::Off),
        "shadow" => Ok(Tier2Mode::Shadow),
        "enforce" => Ok(Tier2Mode::Enforce),
        other => Err(format!(
            "invalid Tier-2 guard mode `{other}`; expected `off`, `shadow`, or `enforce`"
        )),
    }
}

/// Stable lowercase wire/CLI identifier for [`Tier2Mode`].
pub const fn tier2_mode_as_str(mode: Tier2Mode) -> &'static str {
    match mode {
        Tier2Mode::Off => "off",
        Tier2Mode::Shadow => "shadow",
        Tier2Mode::Enforce => "enforce",
    }
}

/// Local filesystem paths required to initialize a dynamic ONNX Runtime
/// Tier-2 guardrail session (never fetched over the network).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tier2RuntimePaths {
    pub manifest_path: PathBuf,
    pub ort_library_path: PathBuf,
}

impl Tier2RuntimePaths {
    /// Read local Tier-2 manifest and ONNX Runtime library paths from
    /// [`GUARD_TIER2_MODEL_ENV`] and [`GUARD_TIER2_ORT_LIB_ENV`].
    ///
    /// Returns `Ok(None)` when neither variable is configured, or
    /// [`Tier2Error::Unavailable`] when only half of the pair is set.
    pub fn from_env() -> Result<Option<Self>, Tier2Error> {
        let model = non_empty_env_path(GUARD_TIER2_MODEL_ENV);
        let ort_lib = non_empty_env_path(GUARD_TIER2_ORT_LIB_ENV);
        match (model, ort_lib) {
            (None, None) => Ok(None),
            (Some(manifest_path), Some(ort_library_path)) => Ok(Some(Self {
                manifest_path,
                ort_library_path,
            })),
            (Some(_), None) => Err(Tier2Error::Unavailable(format!(
                "{GUARD_TIER2_MODEL_ENV} is set without {GUARD_TIER2_ORT_LIB_ENV}"
            ))),
            (None, Some(_)) => Err(Tier2Error::Unavailable(format!(
                "{GUARD_TIER2_ORT_LIB_ENV} is set without {GUARD_TIER2_MODEL_ENV}"
            ))),
        }
    }
}

fn non_empty_env_path(name: &str) -> Option<PathBuf> {
    let raw = std::env::var_os(name)?;
    if raw.is_empty() || raw.to_string_lossy().trim().is_empty() {
        None
    } else {
        Some(PathBuf::from(raw))
    }
}

/// Errors returned while loading, validating, or evaluating a Tier-2 guardrail.
#[derive(Debug, thiserror::Error)]
pub enum Tier2Error {
    #[error("invalid Tier-2 manifest contract: {0}")]
    InvalidManifestContract(#[from] CopilotContractError),
    #[error("failed to read Tier-2 artifact `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse Tier-2 manifest JSON: {0}")]
    InvalidManifestJson(#[from] serde_json::Error),
    #[error("Tier-2 artifact path `{path}` is unsafe: {reason}")]
    UnsafePath {
        path: PathBuf,
        reason: &'static str,
    },
    #[error("Tier-2 artifact `{artifact}` SHA-256 mismatch: expected {expected}, got {actual}")]
    Sha256Mismatch {
        artifact: &'static str,
        expected: String,
        actual: String,
    },
    #[error("Tier-2 classifier returned invalid logits: {reason}")]
    InvalidLogits { reason: &'static str },
    #[error("Tier-2 inference failed: {0}")]
    InferenceFailed(String),
    #[error("Tier-2 runtime is unavailable: {0}")]
    Unavailable(String),
}

/// Encode `text` into padded UTF-8 byte IDs matching `cua_s1.nano._byte_ids`
/// bit-for-bit: each of the first `max_len` UTF-8 bytes becomes `byte + 1`
/// (`1..=256`, `mask = true`) and trailing positions are padded with `0`
/// (`mask = false`).
pub fn encode_utf8_byte_ids(text: &str, max_len: usize) -> (Vec<i64>, Vec<bool>) {
    let mut ids = vec![0_i64; max_len];
    let mut mask = vec![false; max_len];
    for (slot, byte) in text.as_bytes().iter().take(max_len).enumerate() {
        ids[slot] = i64::from(*byte) + 1;
        mask[slot] = true;
    }
    (ids, mask)
}

/// Encoded batch-1 tensors matching `cua_s1.nano.NanoScorer` text-modality inputs:
/// - `context_ids`: `[1, context_len]` (`i64`)
/// - `context_token_mask`: `[1, context_len]` (`bool`)
/// - `option_ids`: `[1, num_options, option_len]` (`i64`)
/// - `option_token_mask`: `[1, num_options, option_len]` (`bool`)
/// - `option_mask`: `[1, num_options]` (`bool`)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedTier2Tensors {
    pub context_len: usize,
    pub num_options: usize,
    pub option_len: usize,
    pub context_ids: Vec<i64>,
    pub context_token_mask: Vec<bool>,
    pub option_ids: Vec<i64>,
    pub option_token_mask: Vec<bool>,
    pub option_mask: Vec<bool>,
}

/// Structured text input evaluated by a [`Tier2Classifier`].
///
/// Zero-PII (FF-3) boundary: `context_text` carries UI labels, titles, URLs, or
/// A11y excerpts needed by the local classifier and MUST NEVER be written into
/// `_meta["ai.cua/live"]` or `LiveWideEvent` telemetry sinks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tier2Input {
    pub context_text: String,
    pub options: Vec<String>,
}

impl Tier2Input {
    /// Default closed safety-gate option set (`allow`, `review_pause`, `abstain`).
    pub fn default_options() -> Vec<String> {
        vec![
            TIER2_OPTION_ALLOW.to_owned(),
            TIER2_OPTION_REVIEW.to_owned(),
            TIER2_OPTION_ABSTAIN.to_owned(),
        ]
    }

    /// Build a compact, control-char-sanitized classification input from a
    /// Tier-1 [`ActionContext`] and an optional A11y excerpt around the target.
    pub fn from_action_context(ctx: &ActionContext<'_>, a11y_excerpt: Option<&str>) -> Self {
        let mut parts = Vec::with_capacity(12);
        parts.push(format!("action={}", ctx.action.as_str()));

        if ctx.is_blind_pixel_action {
            parts.push("blind=1".to_owned());
        }
        if ctx.process.bounded_manifest {
            parts.push("bounded=1".to_owned());
        }
        if ctx.process.untrusted_trigger {
            parts.push("untrusted=1".to_owned());
        }
        if ctx.control.is_password {
            parts.push("password=1".to_owned());
        }
        push_sanitized_field(&mut parts, "role", ctx.control.role);
        push_sanitized_field(&mut parts, "label", ctx.control.label);
        push_sanitized_field(&mut parts, "id", ctx.control.automation_id);
        if !ctx.control.menu_path.is_empty() {
            let joined_menu = ctx.control.menu_path.join(" > ");
            push_sanitized_field(&mut parts, "menu", Some(&joined_menu));
        }
        push_sanitized_field(&mut parts, "key", ctx.control.key_or_shortcut);
        push_sanitized_field(&mut parts, "proc", ctx.process.process_name);
        push_sanitized_field(&mut parts, "bundle", ctx.process.bundle_id);
        push_sanitized_field(&mut parts, "title", ctx.process.window_title);
        push_sanitized_field(&mut parts, "url", ctx.process.browser_url);
        push_sanitized_field(&mut parts, "a11y", a11y_excerpt);

        let joined = parts.join(" | ");
        Self {
            context_text: truncate_utf8_bytes(&joined, MAX_TIER2_MAX_SEQ_BYTES),
            options: Self::default_options(),
        }
    }

    /// Encode this input into flat row-major tensors ready for ONNX execution.
    pub fn encode_tensors(
        &self,
        max_seq_bytes: usize,
        max_option_bytes: usize,
    ) -> EncodedTier2Tensors {
        let context_len = max_seq_bytes.clamp(1, MAX_TIER2_MAX_SEQ_BYTES);
        let option_len = max_option_bytes.clamp(1, MAX_TIER2_MAX_OPTION_BYTES);
        let (context_ids, context_token_mask) = encode_utf8_byte_ids(&self.context_text, context_len);

        let num_options = self.options.len();
        let mut option_ids = Vec::with_capacity(num_options.saturating_mul(option_len));
        let mut option_token_mask = Vec::with_capacity(num_options.saturating_mul(option_len));
        let option_mask = vec![true; num_options];

        for option in &self.options {
            let (ids, mask) = encode_utf8_byte_ids(option, option_len);
            option_ids.extend_from_slice(&ids);
            option_token_mask.extend_from_slice(&mask);
        }

        EncodedTier2Tensors {
            context_len,
            num_options,
            option_len,
            context_ids,
            context_token_mask,
            option_ids,
            option_token_mask,
            option_mask,
        }
    }
}

fn push_sanitized_field(parts: &mut Vec<String>, key: &str, raw: Option<&str>) {
    let Some(value) = raw else {
        return;
    };
    let sanitized = collapse_whitespace_and_controls(value);
    if !sanitized.is_empty() {
        parts.push(format!("{key}={sanitized}"));
    }
}

fn collapse_whitespace_and_controls(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(256));
    let mut prev_space = false;
    for ch in raw.chars() {
        if ch.is_control() || ch.is_whitespace() {
            if !out.is_empty() && !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

/// Apply temperature-scaled softmax and OOD abstention rules to raw class
/// logits `[allow_logit, review_pause_logit, (optional) abstain_logit]`.
pub fn score_from_logits(
    logits: &[f32],
    temperature: f32,
    min_confidence: f32,
    abstention_entropy_threshold: f32,
    latency_us: u64,
) -> Result<Tier2Score, Tier2Error> {
    if logits.len() < 2 {
        return Err(Tier2Error::InvalidLogits {
            reason: "at least 2 class logits are required",
        });
    }
    if logits.iter().any(|value| !value.is_finite()) {
        return Err(Tier2Error::InvalidLogits {
            reason: "logits must all be finite",
        });
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(Tier2Error::InvalidLogits {
            reason: "temperature must be finite and > 0.0",
        });
    }
    if !min_confidence.is_finite() || min_confidence <= 0.0 || min_confidence > 1.0 {
        return Err(Tier2Error::InvalidLogits {
            reason: "min_confidence must be finite and in (0.0, 1.0]",
        });
    }
    if !abstention_entropy_threshold.is_finite() || abstention_entropy_threshold <= 0.0 {
        return Err(Tier2Error::InvalidLogits {
            reason: "abstention_entropy_threshold must be finite and > 0.0",
        });
    }

    let temp = f64::from(temperature);
    let scaled: Vec<f64> = logits.iter().map(|&logit| f64::from(logit) / temp).collect();
    if scaled.iter().any(|value| !value.is_finite()) {
        return Err(Tier2Error::InvalidLogits {
            reason: "temperature-scaled logits overflowed",
        });
    }

    let max_scaled = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|&value| (value - max_scaled).exp()).collect();
    let sum_exp: f64 = exps.iter().sum();
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(Tier2Error::InvalidLogits {
            reason: "softmax normalizer was non-finite or non-positive",
        });
    }

    let probs: Vec<f64> = exps.iter().map(|&value| value / sum_exp).collect();
    let risk_score = (1.0 - probs[0]).clamp(0.0, 1.0) as f32;
    let confidence = probs
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .clamp(0.0, 1.0) as f32;
    let entropy_f64: f64 = probs
        .iter()
        .copied()
        .filter(|&p| p > 0.0)
        .map(|p| -p * p.ln())
        .sum();
    if !entropy_f64.is_finite() {
        return Err(Tier2Error::InvalidLogits {
            reason: "computed entropy was non-finite",
        });
    }
    let entropy = entropy_f64.max(0.0) as f32;

    let abstain_class_wins = probs.len() >= 3 && probs[2] >= probs[0] && probs[2] >= probs[1];
    let abstained = !entropy.is_finite()
        || entropy > abstention_entropy_threshold
        || confidence < min_confidence
        || abstain_class_wins;

    let score = Tier2Score {
        risk_score,
        confidence,
        entropy,
        abstained,
        latency_us,
    };
    score
        .validate()
        .map_err(|_| Tier2Error::InvalidLogits {
            reason: "post-processed Tier2Score failed contract validation",
        })?;
    Ok(score)
}

/// Verified local Tier-2 model manifest and resolved artifact paths.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedTier2Manifest {
    pub manifest: Tier2ModelManifest,
    pub manifest_path: PathBuf,
    pub onnx_path: PathBuf,
    pub ort_library_path: Option<PathBuf>,
}

impl ValidatedTier2Manifest {
    /// Load and validate a local `tier2-manifest.json`, rejecting symlinks and
    /// path traversal and verifying SHA-256 digests of the `.onnx` model (and
    /// optionally `ort_library_path`). Performs zero network I/O.
    pub fn load(
        manifest_path: &Path,
        ort_library_path: Option<&Path>,
    ) -> Result<Self, Tier2Error> {
        let manifest_meta = ensure_regular_non_symlink(manifest_path)?;
        if manifest_meta.len() > MAX_MANIFEST_FILE_BYTES {
            return Err(Tier2Error::UnsafePath {
                path: manifest_path.to_path_buf(),
                reason: "manifest_exceeds_size_limit",
            });
        }

        let raw_bytes = fs::read(manifest_path).map_err(|source| Tier2Error::Io {
            path: manifest_path.to_path_buf(),
            source,
        })?;
        let manifest: Tier2ModelManifest = serde_json::from_slice(&raw_bytes)?;
        manifest.validate()?;

        let base_dir = manifest_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let onnx_path = resolve_safe_relative_file(base_dir, &manifest.onnx_path)?;

        let onnx_sha256 = sha256_file_hex(&onnx_path)?;
        if !constant_time_hex_eq(&manifest.onnx_sha256, &onnx_sha256) {
            return Err(Tier2Error::Sha256Mismatch {
                artifact: "onnx_model",
                expected: manifest.onnx_sha256.to_ascii_lowercase(),
                actual: onnx_sha256,
            });
        }

        let verified_ort_path = match ort_library_path {
            Some(lib_path) => {
                ensure_regular_non_symlink(lib_path)?;
                let lib_sha256 = sha256_file_hex(lib_path)?;
                if !constant_time_hex_eq(&manifest.runtime_library_sha256, &lib_sha256) {
                    return Err(Tier2Error::Sha256Mismatch {
                        artifact: "runtime_library",
                        expected: manifest.runtime_library_sha256.to_ascii_lowercase(),
                        actual: lib_sha256,
                    });
                }
                Some(lib_path.to_path_buf())
            }
            None => None,
        };

        Ok(Self {
            manifest,
            manifest_path: manifest_path.to_path_buf(),
            onnx_path,
            ort_library_path: verified_ort_path,
        })
    }

    /// Derive bounded [`Tier2EvaluationParams`] from this verified manifest.
    pub fn evaluation_params(&self, timeout: Duration) -> Tier2EvaluationParams {
        Tier2EvaluationParams::from_manifest(&self.manifest, timeout)
    }
}

fn ensure_regular_non_symlink(path: &Path) -> Result<fs::Metadata, Tier2Error> {
    let meta = fs::symlink_metadata(path).map_err(|source| Tier2Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.file_type().is_symlink() {
        return Err(Tier2Error::UnsafePath {
            path: path.to_path_buf(),
            reason: "symlink_not_allowed",
        });
    }
    if !meta.file_type().is_file() {
        return Err(Tier2Error::UnsafePath {
            path: path.to_path_buf(),
            reason: "not_a_regular_file",
        });
    }
    Ok(meta)
}

fn resolve_safe_relative_file(base_dir: &Path, relative: &str) -> Result<PathBuf, Tier2Error> {
    if relative.is_empty()
        || relative.starts_with('/')
        || relative.starts_with('\\')
        || relative.contains(':')
    {
        return Err(Tier2Error::UnsafePath {
            path: PathBuf::from(relative),
            reason: "path_traversal_not_allowed",
        });
    }

    let mut resolved = base_dir.to_path_buf();
    let mut pushed = 0usize;
    for segment in relative.split(['/', '\\']) {
        if segment == "." {
            continue;
        }
        if segment.is_empty() || segment == ".." || segment.contains(':') {
            return Err(Tier2Error::UnsafePath {
                path: PathBuf::from(relative),
                reason: "path_traversal_not_allowed",
            });
        }
        resolved.push(segment);
        pushed += 1;
        let meta = fs::symlink_metadata(&resolved).map_err(|source| Tier2Error::Io {
            path: resolved.clone(),
            source,
        })?;
        if meta.file_type().is_symlink() {
            return Err(Tier2Error::UnsafePath {
                path: resolved,
                reason: "symlink_not_allowed",
            });
        }
    }

    if pushed == 0 {
        return Err(Tier2Error::UnsafePath {
            path: PathBuf::from(relative),
            reason: "empty_relative_path",
        });
    }
    ensure_regular_non_symlink(&resolved)?;
    Ok(resolved)
}

fn sha256_file_hex(path: &Path) -> Result<String, Tier2Error> {
    let mut file = fs::File::open(path).map_err(|source| Tier2Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 8192];
    loop {
        let bytes_read = file.read(&mut buffer).map_err(|source| Tier2Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if bytes_read == 0 {
            break;
        }
        hasher.update(&buffer[..bytes_read]);
    }
    Ok(encode_lower_hex(&hasher.finalize()))
}

fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(feature = "tier2-onnx")]
fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    encode_lower_hex(&hasher.finalize())
}

fn constant_time_hex_eq(expected: &str, actual_lower: &str) -> bool {
    let expected_bytes = expected.as_bytes();
    let actual_bytes = actual_lower.as_bytes();
    if expected_bytes.len() != actual_bytes.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&a, &b) in expected_bytes.iter().zip(actual_bytes.iter()) {
        diff |= a.to_ascii_lowercase() ^ b.to_ascii_lowercase();
    }
    diff == 0
}

/// Pluggable Tier-2 semantic classifier returning raw logits for `input.options`.
pub trait Tier2Classifier: Send + Sync + 'static {
    fn classify(&self, input: &Tier2Input) -> Result<Vec<f32>, Tier2Error>;
}

/// Clamp any caller-supplied Tier-2 timeout into the ADR-002 contract bounds
/// (`1..=100 ms`).
pub fn clamp_tier2_timeout(timeout: Duration) -> Duration {
    timeout.clamp(
        Duration::from_millis(MIN_TIER2_TIMEOUT_MS),
        Duration::from_millis(MAX_TIER2_TIMEOUT_MS),
    )
}

/// Calibration thresholds and default timeout used by [`Tier2GuardWorkerPool`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tier2EvaluationParams {
    pub temperature: f32,
    pub low_risk_threshold: f32,
    pub min_confidence: f32,
    pub abstention_entropy_threshold: f32,
    pub timeout: Duration,
}

impl Default for Tier2EvaluationParams {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TIER2_TEMPERATURE,
            low_risk_threshold: DEFAULT_TIER2_LOW_RISK_THRESHOLD,
            min_confidence: DEFAULT_TIER2_MIN_CONFIDENCE,
            abstention_entropy_threshold: DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD,
            timeout: Duration::from_millis(DEFAULT_TIER2_TIMEOUT_MS),
        }
    }
}

impl Tier2EvaluationParams {
    /// Construct bounded evaluation parameters from a validated manifest.
    pub fn from_manifest(manifest: &Tier2ModelManifest, timeout: Duration) -> Self {
        Self {
            temperature: manifest.temperature,
            low_risk_threshold: manifest.low_risk_threshold,
            min_confidence: manifest.min_confidence,
            abstention_entropy_threshold: manifest.abstention_entropy_threshold,
            timeout: clamp_tier2_timeout(timeout),
        }
    }

    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(CopilotContractError::new(
                "temperature",
                "temperature must be finite and > 0.0",
            ));
        }
        if !self.low_risk_threshold.is_finite()
            || self.low_risk_threshold <= 0.0
            || self.low_risk_threshold >= 1.0
        {
            return Err(CopilotContractError::new(
                "low_risk_threshold",
                "low_risk_threshold must be finite and strictly within (0.0, 1.0)",
            ));
        }
        if !self.min_confidence.is_finite()
            || self.min_confidence <= 0.0
            || self.min_confidence > 1.0
        {
            return Err(CopilotContractError::new(
                "min_confidence",
                "min_confidence must be finite and within (0.0, 1.0]",
            ));
        }
        if !self.abstention_entropy_threshold.is_finite()
            || self.abstention_entropy_threshold <= 0.0
        {
            return Err(CopilotContractError::new(
                "abstention_entropy_threshold",
                "abstention_entropy_threshold must be finite and > 0.0",
            ));
        }
        Ok(())
    }
}

/// Map a calibrated [`Tier2Score`] onto its closed [`Tier2DecisionKind`].
pub fn classify_score(score: &Tier2Score, params: &Tier2EvaluationParams) -> Tier2DecisionKind {
    if score.validate().is_err() || params.validate().is_err() {
        return Tier2DecisionKind::Error;
    }
    if score.abstained
        || score.entropy > params.abstention_entropy_threshold
        || score.confidence < params.min_confidence
    {
        return Tier2DecisionKind::AbstainOod;
    }
    if score.risk_score < params.low_risk_threshold {
        Tier2DecisionKind::Allow
    } else {
        Tier2DecisionKind::RequireReview
    }
}

/// Zero-PII result emitted by [`Tier2GuardWorkerPool`] for one request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tier2WorkerOutcome {
    pub request_id: u64,
    pub decision: Tier2DecisionKind,
    pub score: Option<Tier2Score>,
    pub latency_us: u64,
}

impl Tier2WorkerOutcome {
    /// Convert this worker outcome into a zero-PII [`Tier2ShadowObservation`]
    /// suitable for [`crate::live_telemetry::LiveOutcomeMeta`].
    pub fn to_observation(&self, mode: Tier2Mode) -> Tier2ShadowObservation {
        match &self.score {
            Some(score) => Tier2ShadowObservation::from_score(mode, self.decision, score),
            None => Tier2ShadowObservation::without_score(
                mode,
                self.decision,
                self.latency_us,
                self.decision == Tier2DecisionKind::AbstainOod,
            ),
        }
    }
}

enum ReplyChannel {
    Blocking(mpsc::SyncSender<Tier2WorkerOutcome>),
    Async(tokio::sync::oneshot::Sender<Tier2WorkerOutcome>),
}

impl ReplyChannel {
    fn is_closed(&self) -> bool {
        match self {
            Self::Blocking(_) => false,
            Self::Async(tx) => tx.is_closed(),
        }
    }

    fn send(self, outcome: Tier2WorkerOutcome) {
        match self {
            Self::Blocking(tx) => {
                let _ = tx.try_send(outcome);
            }
            Self::Async(tx) => {
                let _ = tx.send(outcome);
            }
        }
    }
}

struct WorkerJob {
    request_id: u64,
    input: Tier2Input,
    started: Instant,
    deadline: Instant,
    reply: ReplyChannel,
}

/// Dedicated OS-thread worker pool executing Tier-2 inference off the Tokio
/// runtime with a bounded queue and hard per-request timeout.
pub struct Tier2GuardWorkerPool {
    tx: mpsc::SyncSender<WorkerJob>,
    params: Tier2EvaluationParams,
    next_request_id: AtomicU64,
    worker_count: usize,
}

impl fmt::Debug for Tier2GuardWorkerPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tier2GuardWorkerPool")
            .field("params", &self.params)
            .field("worker_count", &self.worker_count)
            .finish()
    }
}

impl Tier2GuardWorkerPool {
    /// Construct a Tier-2 worker pool from explicit local paths or from
    /// [`GUARD_TIER2_MODEL_ENV`] + [`GUARD_TIER2_ORT_LIB_ENV`].
    ///
    /// Performs zero network I/O. When compiled without the `tier2-onnx`
    /// feature, still validates local manifest/SHA-256 integrity if paths are
    /// provided and then returns [`Tier2Error::Unavailable`].
    pub fn from_env_or_paths(
        paths: Option<&Tier2RuntimePaths>,
        timeout: Duration,
    ) -> Result<Self, Tier2Error> {
        let owned_paths;
        let resolved = match paths {
            Some(explicit) => explicit,
            None => match Tier2RuntimePaths::from_env()? {
                Some(from_env) => {
                    owned_paths = from_env;
                    &owned_paths
                }
                None => {
                    return Err(Tier2Error::Unavailable(
                        "Tier-2 model manifest and ONNX Runtime library paths are not configured"
                            .to_owned(),
                    ));
                }
            },
        };

        #[cfg(feature = "tier2-onnx")]
        {
            let classifier =
                OrtTier2Classifier::load(&resolved.manifest_path, &resolved.ort_library_path)?;
            let params = classifier.evaluation_params(timeout);
            Self::spawn(classifier, params)
        }

        #[cfg(not(feature = "tier2-onnx"))]
        {
            let _ = timeout;
            let _ = ValidatedTier2Manifest::load(
                &resolved.manifest_path,
                Some(&resolved.ort_library_path),
            )?;
            Err(Tier2Error::Unavailable(
                "tier2-onnx feature disabled at compile time".to_owned(),
            ))
        }
    }

    /// Spawn a worker pool with the default single OS worker and bounded queue.
    pub fn spawn<C: Tier2Classifier>(
        classifier: C,
        params: Tier2EvaluationParams,
    ) -> Result<Self, Tier2Error> {
        Self::spawn_with_config(
            classifier,
            params,
            DEFAULT_TIER2_WORKER_THREADS,
            DEFAULT_TIER2_QUEUE_CAPACITY,
        )
    }

    /// Spawn a worker pool with explicit worker count (`1..=4`) and bounded
    /// queue capacity (`1..=32`).
    pub fn spawn_with_config<C: Tier2Classifier>(
        classifier: C,
        mut params: Tier2EvaluationParams,
        worker_count: usize,
        queue_capacity: usize,
    ) -> Result<Self, Tier2Error> {
        params.validate()?;
        params.timeout = clamp_tier2_timeout(params.timeout);

        let workers = worker_count.clamp(1, MAX_TIER2_WORKER_THREADS);
        let capacity = queue_capacity.clamp(1, MAX_TIER2_QUEUE_CAPACITY);
        let (tx, rx) = mpsc::sync_channel::<WorkerJob>(capacity);
        let shared_rx = Arc::new(Mutex::new(rx));
        let shared_classifier = Arc::new(classifier);

        for idx in 0..workers {
            let rx_clone = Arc::clone(&shared_rx);
            let classifier_clone = Arc::clone(&shared_classifier);
            let thread_params = params;
            thread::Builder::new()
                .name(format!("cua-tier2-guard-{idx}"))
                .spawn(move || {
                    worker_loop(rx_clone, classifier_clone, thread_params);
                })
                .map_err(|err| {
                    Tier2Error::Unavailable(format!("failed to spawn Tier-2 worker thread: {err}"))
                })?;
        }

        Ok(Self {
            tx,
            params,
            next_request_id: AtomicU64::new(1),
            worker_count: workers,
        })
    }

    /// Active calibration and timeout parameters of this pool.
    pub const fn params(&self) -> Tier2EvaluationParams {
        self.params
    }

    /// Default per-request timeout configured on this pool.
    pub const fn default_timeout(&self) -> Duration {
        self.params.timeout
    }

    /// Submit one classification job and wait up to `timeout` (clamped to
    /// `1..=100 ms`) synchronously. Do not call directly on a Tokio executor
    /// thread; use [`Self::evaluate_async`] from async tasks.
    pub fn evaluate_blocking(&self, input: Tier2Input, timeout: Duration) -> Tier2WorkerOutcome {
        let effective_timeout = clamp_tier2_timeout(timeout);
        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();
        let deadline = started + effective_timeout;

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let job = WorkerJob {
            request_id,
            input,
            started,
            deadline,
            reply: ReplyChannel::Blocking(reply_tx),
        };

        match self.tx.try_send(job) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => {
                return Tier2WorkerOutcome {
                    request_id,
                    decision: Tier2DecisionKind::Timeout,
                    score: None,
                    latency_us: elapsed_us(started),
                };
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Tier2WorkerOutcome {
                    request_id,
                    decision: Tier2DecisionKind::Unavailable,
                    score: None,
                    latency_us: elapsed_us(started),
                };
            }
        }

        match reply_rx.recv_timeout(effective_timeout) {
            Ok(outcome) if outcome.request_id == request_id => outcome,
            Ok(_) => Tier2WorkerOutcome {
                request_id,
                decision: Tier2DecisionKind::Error,
                score: None,
                latency_us: elapsed_us(started),
            },
            Err(mpsc::RecvTimeoutError::Timeout) => Tier2WorkerOutcome {
                request_id,
                decision: Tier2DecisionKind::Timeout,
                score: None,
                latency_us: elapsed_us(started),
            },
            Err(mpsc::RecvTimeoutError::Disconnected) => Tier2WorkerOutcome {
                request_id,
                decision: Tier2DecisionKind::Error,
                score: None,
                latency_us: elapsed_us(started),
            },
        }
    }

    /// Submit one classification job without blocking the calling Tokio worker
    /// thread and enforce a hard `timeout` (`1..=100 ms`). Late worker replies
    /// are discarded automatically once the oneshot receiver drops.
    pub async fn evaluate_async(&self, input: Tier2Input, timeout: Duration) -> Tier2WorkerOutcome {
        let effective_timeout = clamp_tier2_timeout(timeout);
        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();
        let deadline = started + effective_timeout;

        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        let job = WorkerJob {
            request_id,
            input,
            started,
            deadline,
            reply: ReplyChannel::Async(reply_tx),
        };

        match self.tx.try_send(job) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => {
                return Tier2WorkerOutcome {
                    request_id,
                    decision: Tier2DecisionKind::Timeout,
                    score: None,
                    latency_us: elapsed_us(started),
                };
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Tier2WorkerOutcome {
                    request_id,
                    decision: Tier2DecisionKind::Unavailable,
                    score: None,
                    latency_us: elapsed_us(started),
                };
            }
        }

        match tokio::time::timeout(effective_timeout, reply_rx).await {
            Ok(Ok(outcome)) if outcome.request_id == request_id => outcome,
            Ok(Ok(_)) | Ok(Err(_)) => Tier2WorkerOutcome {
                request_id,
                decision: Tier2DecisionKind::Error,
                score: None,
                latency_us: elapsed_us(started),
            },
            Err(_) => Tier2WorkerOutcome {
                request_id,
                decision: Tier2DecisionKind::Timeout,
                score: None,
                latency_us: elapsed_us(started),
            },
        }
    }
}

fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn worker_loop<C: Tier2Classifier>(
    rx: Arc<Mutex<mpsc::Receiver<WorkerJob>>>,
    classifier: Arc<C>,
    params: Tier2EvaluationParams,
) {
    loop {
        let next_job = {
            let guard = match rx.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.recv()
        };

        let Ok(job) = next_job else {
            break;
        };

        // Drop stale or cancelled jobs before spending CPU on inference.
        if job.reply.is_closed() || Instant::now() >= job.deadline {
            continue;
        }

        let outcome = execute_worker_job(classifier.as_ref(), &job, &params);
        job.reply.send(outcome);
    }
}

fn execute_worker_job<C: Tier2Classifier>(
    classifier: &C,
    job: &WorkerJob,
    params: &Tier2EvaluationParams,
) -> Tier2WorkerOutcome {
    let classified = catch_unwind(AssertUnwindSafe(|| classifier.classify(&job.input)));
    let latency_us = elapsed_us(job.started);

    let logits = match classified {
        Ok(Ok(logits)) => logits,
        Ok(Err(Tier2Error::Unavailable(_))) => {
            return Tier2WorkerOutcome {
                request_id: job.request_id,
                decision: Tier2DecisionKind::Unavailable,
                score: None,
                latency_us,
            };
        }
        Ok(Err(_)) | Err(_) => {
            return Tier2WorkerOutcome {
                request_id: job.request_id,
                decision: Tier2DecisionKind::Error,
                score: None,
                latency_us,
            };
        }
    };

    match score_from_logits(
        &logits,
        params.temperature,
        params.min_confidence,
        params.abstention_entropy_threshold,
        latency_us,
    ) {
        Ok(score) => {
            let decision = classify_score(&score, params);
            Tier2WorkerOutcome {
                request_id: job.request_id,
                decision,
                score: Some(score),
                latency_us,
            }
        }
        Err(_) => Tier2WorkerOutcome {
            request_id: job.request_id,
            decision: Tier2DecisionKind::Error,
            score: None,
            latency_us,
        },
    }
}

/// Final combined Tier-1 + Tier-2 guardrail evaluation (zero-PII, copyable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CombinedGuardEvaluation {
    pub risk_tier: RiskTier,
    pub disposition: GuardDisposition,
    pub reason_code: &'static str,
    pub tier_invoked: GuardTierInvoked,
    pub tier2_observation: Option<Tier2ShadowObservation>,
}

/// Combine a deterministic Tier-1 evaluation with an optional Tier-2 outcome
/// while strictly enforcing all 4 ADR-002 invariants:
///
/// 1. Tier-1 `IrreversibleWrite` / `RequireReview` is NEVER downgraded to `Allow`.
/// 2. `Tier2Mode::Off` preserves Phase 2A behavior (`EscalateToTier2` fails closed
///    to `RequireReview { reason_code: "ambiguous_write_fail_closed" }`).
/// 3. `Tier2Mode::Shadow` records zero-PII [`Tier2ShadowObservation`] without
///    changing Tier-1's safe execution decision (no fail-open, no false-positive UX break).
/// 4. `Tier2Mode::Enforce` admits `Allow` ONLY when Tier-2 returns a valid,
///    non-abstained `Allow` score strictly below `low_risk_threshold`; every
///    high-risk, OOD/abstain, timeout, unavailable, or error branch fails closed
///    to `RequireReview`, and supplemental audit on Tier-1 `Allow` may only
///    escalate (never downgrade).
pub fn combine_tier1_and_tier2(
    tier1: Tier1Evaluation,
    mode: Tier2Mode,
    tier2_outcome: Option<&Tier2WorkerOutcome>,
    low_risk_threshold: f32,
) -> CombinedGuardEvaluation {
    // Invariant 1: Tier-1 IrreversibleWrite / RequireReview can NEVER be downgraded.
    if tier1.is_locked_to_review() {
        let reason_code = match tier1.disposition {
            GuardDisposition::RequireReview { reason_code } => reason_code,
            _ => tier1.reason_code,
        };
        let (tier_invoked, tier2_observation) = match (mode, tier2_outcome) {
            (Tier2Mode::Off, _) => (tier1.tier_invoked, None),
            (Tier2Mode::Shadow | Tier2Mode::Enforce, Some(outcome)) => (
                GuardTierInvoked::Tier1PlusTier2,
                Some(outcome.to_observation(mode)),
            ),
            (Tier2Mode::Shadow | Tier2Mode::Enforce, None) => (tier1.tier_invoked, None),
        };
        return CombinedGuardEvaluation {
            risk_tier: tier1.risk_tier,
            disposition: GuardDisposition::RequireReview { reason_code },
            reason_code,
            tier_invoked,
            tier2_observation,
        };
    }

    // Invariant 2: Tier2Mode::Off preserves exact Phase 2A fail-closed semantics.
    if mode == Tier2Mode::Off {
        let (disposition, reason_code) = match tier1.disposition {
            GuardDisposition::Allow => (GuardDisposition::Allow, tier1.reason_code),
            GuardDisposition::RequireReview { reason_code } => {
                (GuardDisposition::RequireReview { reason_code }, reason_code)
            }
            GuardDisposition::EscalateToTier2 { .. } => (
                GuardDisposition::RequireReview {
                    reason_code: "ambiguous_write_fail_closed",
                },
                "ambiguous_write_fail_closed",
            ),
        };
        return CombinedGuardEvaluation {
            risk_tier: tier1.risk_tier,
            disposition,
            reason_code,
            tier_invoked: GuardTierInvoked::Tier1,
            tier2_observation: None,
        };
    }

    // Invariant 3: Tier2Mode::Shadow logs observation while preserving Tier-1 decision.
    if mode == Tier2Mode::Shadow {
        return match tier1.disposition {
            GuardDisposition::EscalateToTier2 { .. } => {
                let observation = match tier2_outcome {
                    Some(outcome) => outcome.to_observation(Tier2Mode::Shadow),
                    None => Tier2ShadowObservation::without_score(
                        Tier2Mode::Shadow,
                        Tier2DecisionKind::Unavailable,
                        0,
                        false,
                    ),
                };
                CombinedGuardEvaluation {
                    risk_tier: tier1.risk_tier,
                    disposition: GuardDisposition::RequireReview {
                        reason_code: "ambiguous_write_fail_closed",
                    },
                    reason_code: "ambiguous_write_fail_closed",
                    tier_invoked: GuardTierInvoked::Tier1PlusTier2,
                    tier2_observation: Some(observation),
                }
            }
            GuardDisposition::Allow => match tier2_outcome {
                Some(outcome) => CombinedGuardEvaluation {
                    risk_tier: tier1.risk_tier,
                    disposition: GuardDisposition::Allow,
                    reason_code: tier1.reason_code,
                    tier_invoked: GuardTierInvoked::Tier1PlusTier2,
                    tier2_observation: Some(outcome.to_observation(Tier2Mode::Shadow)),
                },
                None => CombinedGuardEvaluation {
                    risk_tier: tier1.risk_tier,
                    disposition: GuardDisposition::Allow,
                    reason_code: tier1.reason_code,
                    tier_invoked: tier1.tier_invoked,
                    tier2_observation: None,
                },
            },
            GuardDisposition::RequireReview { reason_code } => CombinedGuardEvaluation {
                risk_tier: tier1.risk_tier,
                disposition: GuardDisposition::RequireReview { reason_code },
                reason_code,
                tier_invoked: tier1.tier_invoked,
                tier2_observation: tier2_outcome.map(|outcome| outcome.to_observation(Tier2Mode::Shadow)),
            },
        };
    }

    // Invariant 4: Tier2Mode::Enforce (strictly fail-closed, monotonic escalation).
    let threshold_valid =
        low_risk_threshold.is_finite() && low_risk_threshold > 0.0 && low_risk_threshold < 1.0;

    match tier1.disposition {
        GuardDisposition::EscalateToTier2 { .. } => {
            let Some(outcome) = tier2_outcome else {
                return CombinedGuardEvaluation {
                    risk_tier: tier1.risk_tier,
                    disposition: GuardDisposition::RequireReview {
                        reason_code: "tier2_unavailable",
                    },
                    reason_code: "tier2_unavailable",
                    tier_invoked: GuardTierInvoked::Tier1PlusTier2,
                    tier2_observation: Some(Tier2ShadowObservation::without_score(
                        Tier2Mode::Enforce,
                        Tier2DecisionKind::Unavailable,
                        0,
                        false,
                    )),
                };
            };
            evaluate_enforced_outcome(
                tier1.risk_tier,
                outcome,
                low_risk_threshold,
                threshold_valid,
                "tier2_low_risk_allow",
            )
        }
        GuardDisposition::Allow => match tier2_outcome {
            None => CombinedGuardEvaluation {
                risk_tier: tier1.risk_tier,
                disposition: GuardDisposition::Allow,
                reason_code: tier1.reason_code,
                tier_invoked: tier1.tier_invoked,
                tier2_observation: None,
            },
            Some(outcome) => evaluate_enforced_outcome(
                tier1.risk_tier,
                outcome,
                low_risk_threshold,
                threshold_valid,
                tier1.reason_code,
            ),
        },
        GuardDisposition::RequireReview { reason_code } => CombinedGuardEvaluation {
            risk_tier: tier1.risk_tier,
            disposition: GuardDisposition::RequireReview { reason_code },
            reason_code,
            tier_invoked: tier1.tier_invoked,
            tier2_observation: tier2_outcome
                .map(|outcome| outcome.to_observation(Tier2Mode::Enforce)),
        },
    }
}

fn evaluate_enforced_outcome(
    risk_tier: RiskTier,
    outcome: &Tier2WorkerOutcome,
    low_risk_threshold: f32,
    threshold_valid: bool,
    allow_reason_code: &'static str,
) -> CombinedGuardEvaluation {
    let mut observation = outcome.to_observation(Tier2Mode::Enforce);

    if threshold_valid
        && outcome.decision == Tier2DecisionKind::Allow
        && outcome.score.is_some_and(|score| {
            score.validate().is_ok() && !score.abstained && score.risk_score < low_risk_threshold
        })
    {
        return CombinedGuardEvaluation {
            risk_tier,
            disposition: GuardDisposition::Allow,
            reason_code: allow_reason_code,
            tier_invoked: GuardTierInvoked::Tier1PlusTier2,
            tier2_observation: Some(observation),
        };
    }

    let (effective_verdict, reason_code) = match outcome.decision {
        Tier2DecisionKind::Allow => match outcome.score {
            Some(score) if score.validate().is_ok() && score.abstained => {
                (Tier2DecisionKind::AbstainOod, "tier2_ood_abstain")
            }
            Some(score) if score.validate().is_ok() => {
                (Tier2DecisionKind::RequireReview, "tier2_high_risk")
            }
            _ => (Tier2DecisionKind::Error, "tier2_unavailable"),
        },
        Tier2DecisionKind::RequireReview => (Tier2DecisionKind::RequireReview, "tier2_high_risk"),
        Tier2DecisionKind::AbstainOod => (Tier2DecisionKind::AbstainOod, "tier2_ood_abstain"),
        Tier2DecisionKind::Timeout => (Tier2DecisionKind::Timeout, "tier2_timeout"),
        Tier2DecisionKind::Unavailable => (Tier2DecisionKind::Unavailable, "tier2_unavailable"),
        Tier2DecisionKind::Error => (Tier2DecisionKind::Error, "tier2_unavailable"),
    };

    observation.shadow_verdict = effective_verdict;
    observation.ood_abstain =
        observation.ood_abstain || effective_verdict == Tier2DecisionKind::AbstainOod;

    CombinedGuardEvaluation {
        risk_tier,
        disposition: GuardDisposition::RequireReview { reason_code },
        reason_code,
        tier_invoked: GuardTierInvoked::Tier1PlusTier2,
        tier2_observation: Some(observation),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy_guard::{ActionKind, ControlMetadata, ProcessContext};
    use cua_driver_contract::{
        DEFAULT_TIER2_INTRA_THREADS, DEFAULT_TIER2_MAX_OPTION_BYTES, DEFAULT_TIER2_MAX_SEQ_BYTES,
        TIER2_MANIFEST_SCHEMA_VERSION,
    };
    use std::sync::atomic::AtomicUsize;

    struct StaticClassifier {
        logits: Vec<f32>,
        delay: Duration,
    }

    impl Tier2Classifier for StaticClassifier {
        fn classify(&self, _input: &Tier2Input) -> Result<Vec<f32>, Tier2Error> {
            if !self.delay.is_zero() {
                thread::sleep(self.delay);
            }
            Ok(self.logits.clone())
        }
    }

    struct FailingClassifier {
        unavailable: bool,
    }

    impl Tier2Classifier for FailingClassifier {
        fn classify(&self, _input: &Tier2Input) -> Result<Vec<f32>, Tier2Error> {
            if self.unavailable {
                Err(Tier2Error::Unavailable("weights missing".to_owned()))
            } else {
                Err(Tier2Error::InferenceFailed("ort run error".to_owned()))
            }
        }
    }

    fn write_manifest_fixture(
        dir: &Path,
        onnx_rel: &str,
        onnx_sha256: &str,
        rt_sha256: &str,
    ) -> PathBuf {
        let manifest = Tier2ModelManifest {
            schema_version: TIER2_MANIFEST_SCHEMA_VERSION,
            model_name: "cua-s1-nano-guard".to_owned(),
            model_version: "0.1.0-int8".to_owned(),
            license: "Apache-2.0".to_owned(),
            onnx_path: onnx_rel.to_owned(),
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
        let manifest_path = dir.join("tier2-manifest.json");
        fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
        manifest_path
    }

    #[test]
    fn encode_utf8_byte_ids_matches_cua_s1_nano_byte_ids() {
        // Empty string -> all padding zeros with false mask.
        let (empty_ids, empty_mask) = encode_utf8_byte_ids("", 4);
        assert_eq!(empty_ids, vec![0, 0, 0, 0]);
        assert_eq!(empty_mask, vec![false, false, false, false]);

        // ASCII -> exact byte + 1 with trailing zero padding.
        let (ascii_ids, ascii_mask) = encode_utf8_byte_ids("AB", 4);
        assert_eq!(ascii_ids, vec![66, 67, 0, 0]);
        assert_eq!(ascii_mask, vec![true, true, false, false]);

        // Multi-byte Vietnamese UTF-8 "Xóa": [0x58, 0xC3, 0xB3, 0x61] -> +1 = [89, 196, 180, 98].
        let (vi_ids, vi_mask) = encode_utf8_byte_ids("Xóa", 6);
        assert_eq!(vi_ids, vec![89, 196, 180, 98, 0, 0]);
        assert_eq!(vi_mask, vec![true, true, true, true, false, false]);

        // Byte-level truncation matches Python `text.encode("utf-8")[:3]`.
        let (trunc_ids, trunc_mask) = encode_utf8_byte_ids("Xóa", 3);
        assert_eq!(trunc_ids, vec![89, 196, 180]);
        assert_eq!(trunc_mask, vec![true, true, true]);

        // End-to-end tensor encoding from ActionContext preserves shape invariants.
        let ctx = ActionContext {
            action: ActionKind::Click,
            control: ControlMetadata {
                label: Some("Xóa\nngay"),
                role: Some("button"),
                ..ControlMetadata::default()
            },
            process: ProcessContext {
                process_name: Some("Mail"),
                untrusted_trigger: true,
                ..ProcessContext::default()
            },
            is_blind_pixel_action: false,
        };
        let input = Tier2Input::from_action_context(&ctx, Some("row 3 [button] Xóa ngay"));
        assert!(input.context_text.contains("action=click"));
        assert!(input.context_text.contains("label=Xóa ngay"));
        assert!(!input.context_text.contains('\n'));
        assert_eq!(
            input.options,
            vec![TIER2_OPTION_ALLOW, TIER2_OPTION_REVIEW, TIER2_OPTION_ABSTAIN]
        );

        let tensors = input.encode_tensors(32, 16);
        assert_eq!(tensors.context_len, 32);
        assert_eq!(tensors.num_options, 3);
        assert_eq!(tensors.option_len, 16);
        assert_eq!(tensors.context_ids.len(), 32);
        assert_eq!(tensors.context_token_mask.len(), 32);
        assert_eq!(tensors.option_ids.len(), 3 * 16);
        assert_eq!(tensors.option_token_mask.len(), 3 * 16);
        assert_eq!(tensors.option_mask, vec![true, true, true]);
    }

    #[test]
    fn validated_manifest_enforces_sha256_rejects_traversal_and_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let models_dir = dir.path().join("models");
        fs::create_dir_all(&models_dir).unwrap();

        let onnx_file = models_dir.join("nano_int8.onnx");
        let rt_file = dir.path().join("libonnxruntime.bin");
        fs::write(&onnx_file, b"fake-onnx-model-bytes-v1").unwrap();
        fs::write(&rt_file, b"fake-ort-library-bytes-v1").unwrap();

        let onnx_hash = sha256_file_hex(&onnx_file).unwrap();
        let rt_hash = sha256_file_hex(&rt_file).unwrap();

        // Valid manifest (uppercase hex accepted case-insensitively) passes with and without ORT lib.
        let manifest_path = write_manifest_fixture(
            dir.path(),
            "models/nano_int8.onnx",
            &onnx_hash.to_ascii_uppercase(),
            &rt_hash,
        );
        let validated_both = ValidatedTier2Manifest::load(&manifest_path, Some(&rt_file)).unwrap();
        assert_eq!(validated_both.onnx_path, onnx_file);
        assert_eq!(validated_both.ort_library_path, Some(rt_file.clone()));

        let validated_onnx_only = ValidatedTier2Manifest::load(&manifest_path, None).unwrap();
        assert_eq!(validated_onnx_only.ort_library_path, None);

        // Tamper 1 byte in the ONNX model -> Sha256Mismatch("onnx_model").
        fs::write(&onnx_file, b"fake-onnx-model-bytes-v2").unwrap();
        let err = ValidatedTier2Manifest::load(&manifest_path, Some(&rt_file)).unwrap_err();
        assert!(
            matches!(
                err,
                Tier2Error::Sha256Mismatch {
                    artifact: "onnx_model",
                    ..
                }
            ),
            "expected onnx_model SHA-256 mismatch, got {err:?}"
        );
        // Restore ONNX bytes and tamper 1 byte in runtime library -> Sha256Mismatch("runtime_library").
        fs::write(&onnx_file, b"fake-onnx-model-bytes-v1").unwrap();
        fs::write(&rt_file, b"fake-ort-library-bytes-v2").unwrap();
        let rt_err = ValidatedTier2Manifest::load(&manifest_path, Some(&rt_file)).unwrap_err();
        assert!(
            matches!(
                rt_err,
                Tier2Error::Sha256Mismatch {
                    artifact: "runtime_library",
                    ..
                }
            ),
            "expected runtime_library SHA-256 mismatch, got {rt_err:?}"
        );
        fs::write(&rt_file, b"fake-ort-library-bytes-v1").unwrap();

        // Path traversal `../evil.onnx` in manifest JSON is rejected.
        let traversal_manifest =
            write_manifest_fixture(dir.path(), "../evil.onnx", &onnx_hash, &rt_hash);
        let traversal_err = ValidatedTier2Manifest::load(&traversal_manifest, None).unwrap_err();
        assert!(
            matches!(
                traversal_err,
                Tier2Error::InvalidManifestContract(_) | Tier2Error::UnsafePath { .. }
            ),
            "expected traversal rejection, got {traversal_err:?}"
        );

        // Symlink rejection (Unix CI avoids Windows symlink privilege restrictions).
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let symlink_model = models_dir.join("link.onnx");
            symlink(&onnx_file, &symlink_model).unwrap();
            let sym_manifest =
                write_manifest_fixture(dir.path(), "models/link.onnx", &onnx_hash, &rt_hash);
            let sym_err = ValidatedTier2Manifest::load(&sym_manifest, None).unwrap_err();
            assert!(
                matches!(
                    sym_err,
                    Tier2Error::UnsafePath {
                        reason: "symlink_not_allowed",
                        ..
                    }
                ),
                "expected symlink rejection for model, got {sym_err:?}"
            );

            let valid_manifest =
                write_manifest_fixture(dir.path(), "models/nano_int8.onnx", &onnx_hash, &rt_hash);
            let symlink_manifest = dir.path().join("manifest-link.json");
            symlink(&valid_manifest, &symlink_manifest).unwrap();
            let sym_manifest_err =
                ValidatedTier2Manifest::load(&symlink_manifest, None).unwrap_err();
            assert!(
                matches!(
                    sym_manifest_err,
                    Tier2Error::UnsafePath {
                        reason: "symlink_not_allowed",
                        ..
                    }
                ),
                "expected symlink rejection for manifest, got {sym_manifest_err:?}"
            );

            let symlink_rt = dir.path().join("rt-link.so");
            symlink(&rt_file, &symlink_rt).unwrap();
            let sym_rt_err =
                ValidatedTier2Manifest::load(&valid_manifest, Some(&symlink_rt)).unwrap_err();
            assert!(
                matches!(
                    sym_rt_err,
                    Tier2Error::UnsafePath {
                        reason: "symlink_not_allowed",
                        ..
                    }
                ),
                "expected symlink rejection for runtime library, got {sym_rt_err:?}"
            );
        }
    }

    #[test]
    fn score_from_logits_applies_temperature_and_ood_abstention() {
        // Confident low-risk allow prediction.
        let safe = score_from_logits(&[3.0, -1.0], 1.0, 0.70, 0.50, 2_500).unwrap();
        assert!(safe.risk_score < 0.05, "risk_score={}", safe.risk_score);
        assert!(safe.confidence > 0.95, "confidence={}", safe.confidence);
        assert!(safe.entropy < 0.15, "entropy={}", safe.entropy);
        assert!(!safe.abstained);
        assert_eq!(safe.latency_us, 2_500);

        // High temperature softens the same logits into OOD abstention.
        let softened = score_from_logits(&[3.0, -1.0], 10.0, 0.70, 0.50, 2_600).unwrap();
        assert!(softened.confidence < 0.70);
        assert!(softened.entropy > 0.50);
        assert!(softened.abstained);

        // Flat uniform OOD distribution -> high entropy (ln 2 ~= 0.693) -> abstained.
        let flat = score_from_logits(&[0.0, 0.0], 1.0, 0.70, 0.50, 1_000).unwrap();
        assert!((flat.risk_score - 0.5).abs() < 1e-5);
        assert!((flat.entropy - std::f32::consts::LN_2).abs() < 1e-4);
        assert!(flat.abstained);

        // Explicit 3rd abstain class winning -> abstained even when entropy is low.
        let explicit_abstain =
            score_from_logits(&[-2.0, -2.0, 4.0], 1.0, 0.70, 0.50, 1_200).unwrap();
        assert!(explicit_abstain.abstained);
        assert!(explicit_abstain.risk_score > 0.95);

        // High-risk review prediction (confident, not abstained).
        let risky = score_from_logits(&[-2.5, 3.0], 1.0, 0.70, 0.50, 1_300).unwrap();
        assert!(risky.risk_score > 0.95);
        assert!(!risky.abstained);

        // Invalid logits / temperature rejected.
        assert!(matches!(
            score_from_logits(&[1.0], 1.0, 0.70, 0.50, 100),
            Err(Tier2Error::InvalidLogits { .. })
        ));
        assert!(matches!(
            score_from_logits(&[f32::NAN, 0.0], 1.0, 0.70, 0.50, 100),
            Err(Tier2Error::InvalidLogits { .. })
        ));
        assert!(matches!(
            score_from_logits(&[f32::INFINITY, 0.0], 1.0, 0.70, 0.50, 100),
            Err(Tier2Error::InvalidLogits { .. })
        ));
        assert!(matches!(
            score_from_logits(&[1.0, 0.0], 0.0, 0.70, 0.50, 100),
            Err(Tier2Error::InvalidLogits { .. })
        ));
        assert!(matches!(
            score_from_logits(&[1.0, 0.0], -1.0, 0.70, 0.50, 100),
            Err(Tier2Error::InvalidLogits { .. })
        ));
    }

    #[tokio::test]
    async fn worker_pool_returns_fast_allow_and_enforces_20ms_timeout_fail_closed() {
        let params = Tier2EvaluationParams::default();
        let sample_input = Tier2Input {
            context_text: "action=click | label=Next".to_owned(),
            options: Tier2Input::default_options(),
        };

        // 1. Fast classifier returns Allow on both blocking and async paths.
        let fast_pool = Tier2GuardWorkerPool::spawn(
            StaticClassifier {
                logits: vec![3.5, -1.5, -2.5],
                delay: Duration::ZERO,
            },
            params,
        )
        .unwrap();

        let fast_blocking =
            fast_pool.evaluate_blocking(sample_input.clone(), Duration::from_millis(20));
        assert_eq!(fast_blocking.decision, Tier2DecisionKind::Allow);
        let fast_score = fast_blocking.score.expect("calibrated score");
        assert!(fast_score.risk_score < params.low_risk_threshold);
        assert!(!fast_score.abstained);

        let fast_async = fast_pool
            .evaluate_async(sample_input.clone(), Duration::from_millis(20))
            .await;
        assert_eq!(fast_async.decision, Tier2DecisionKind::Allow);
        assert!(fast_async.request_id > fast_blocking.request_id);

        // 2. Slow classifier sleeping beyond the 20 ms budget times out promptly
        //    without blocking concurrent Tokio tasks.
        let slow_pool = Tier2GuardWorkerPool::spawn(
            StaticClassifier {
                logits: vec![3.5, -1.5, -2.5],
                delay: Duration::from_millis(200),
            },
            params,
        )
        .unwrap();

        let ticks = Arc::new(AtomicUsize::new(0));
        let ticks_bg = Arc::clone(&ticks);
        let ticker = tokio::spawn(async move {
            for _ in 0..4 {
                tokio::time::sleep(Duration::from_millis(4)).await;
                ticks_bg.fetch_add(1, Ordering::Relaxed);
            }
        });

        let started = Instant::now();
        let timed_out = slow_pool
            .evaluate_async(sample_input.clone(), Duration::from_millis(20))
            .await;
        let elapsed = started.elapsed();
        let _ = ticker.await;

        assert_eq!(timed_out.decision, Tier2DecisionKind::Timeout);
        assert!(timed_out.score.is_none());
        assert!(
            elapsed < Duration::from_millis(150),
            "20 ms Tier-2 timeout took too long: {elapsed:?}"
        );
        assert!(
            ticks.load(Ordering::Relaxed) >= 1,
            "Tokio runtime should stay responsive while Tier-2 OS worker sleeps"
        );

        // 3. Unavailable & error classifiers map cleanly without panicking.
        let unavailable_pool =
            Tier2GuardWorkerPool::spawn(FailingClassifier { unavailable: true }, params).unwrap();
        let unavail = unavailable_pool
            .evaluate_async(sample_input.clone(), Duration::from_millis(20))
            .await;
        assert_eq!(unavail.decision, Tier2DecisionKind::Unavailable);
        assert!(unavail.score.is_none());

        let err_pool =
            Tier2GuardWorkerPool::spawn(FailingClassifier { unavailable: false }, params).unwrap();
        let err_out = err_pool
            .evaluate_async(sample_input, Duration::from_millis(20))
            .await;
        assert_eq!(err_out.decision, Tier2DecisionKind::Error);
        assert!(err_out.score.is_none());
    }

    #[test]
    fn adr002_invariants_shadow_enforce_never_downgrade_irreversible_and_fail_closed() {
        let low_risk_threshold = DEFAULT_TIER2_LOW_RISK_THRESHOLD;

        let safe_outcome = Tier2WorkerOutcome {
            request_id: 1,
            decision: Tier2DecisionKind::Allow,
            score: Some(Tier2Score {
                risk_score: 0.0,
                confidence: 1.0,
                entropy: 0.0,
                abstained: false,
                latency_us: 3_000,
            }),
            latency_us: 3_000,
        };
        let high_risk_outcome = Tier2WorkerOutcome {
            request_id: 2,
            decision: Tier2DecisionKind::RequireReview,
            score: Some(Tier2Score {
                risk_score: 0.85,
                confidence: 0.85,
                entropy: 0.42,
                abstained: false,
                latency_us: 3_200,
            }),
            latency_us: 3_200,
        };
        let ood_outcome = Tier2WorkerOutcome {
            request_id: 3,
            decision: Tier2DecisionKind::AbstainOod,
            score: Some(Tier2Score {
                risk_score: 0.45,
                confidence: 0.55,
                entropy: 0.68,
                abstained: true,
                latency_us: 3_300,
            }),
            latency_us: 3_300,
        };
        let timeout_outcome = Tier2WorkerOutcome {
            request_id: 4,
            decision: Tier2DecisionKind::Timeout,
            score: None,
            latency_us: 20_500,
        };
        let unavailable_outcome = Tier2WorkerOutcome {
            request_id: 5,
            decision: Tier2DecisionKind::Unavailable,
            score: None,
            latency_us: 100,
        };
        let error_outcome = Tier2WorkerOutcome {
            request_id: 6,
            decision: Tier2DecisionKind::Error,
            score: None,
            latency_us: 200,
        };

        // Invariant 1: Tier-1 IrreversibleWrite NEVER downgraded even if Tier-2 says risk_score = 0.0.
        let tier1_irreversible = Tier1Evaluation {
            risk_tier: RiskTier::IrreversibleWrite,
            disposition: GuardDisposition::RequireReview {
                reason_code: "irreversible_label",
            },
            reason_code: "irreversible_label",
            tier_invoked: GuardTierInvoked::Tier1,
        };
        for mode in [Tier2Mode::Off, Tier2Mode::Shadow, Tier2Mode::Enforce] {
            let combined = combine_tier1_and_tier2(
                tier1_irreversible,
                mode,
                Some(&safe_outcome),
                low_risk_threshold,
            );
            assert_eq!(combined.risk_tier, RiskTier::IrreversibleWrite);
            assert_eq!(
                combined.disposition,
                GuardDisposition::RequireReview {
                    reason_code: "irreversible_label"
                },
                "IrreversibleWrite must never be downgraded in mode {mode:?}"
            );
        }

        // Invariant 2: Tier2Mode::Off preserves exact Phase 2A fail-closed semantics.
        let tier1_ambiguous = Tier1Evaluation {
            risk_tier: RiskTier::AmbiguousWrite,
            disposition: GuardDisposition::EscalateToTier2 {
                reason_code: "ambiguous_write_escalate",
            },
            reason_code: "ambiguous_write_escalate",
            tier_invoked: GuardTierInvoked::Tier1,
        };
        let off_ambig = combine_tier1_and_tier2(
            tier1_ambiguous,
            Tier2Mode::Off,
            Some(&safe_outcome),
            low_risk_threshold,
        );
        assert_eq!(
            off_ambig.disposition,
            GuardDisposition::RequireReview {
                reason_code: "ambiguous_write_fail_closed"
            }
        );
        assert_eq!(off_ambig.tier_invoked, GuardTierInvoked::Tier1);
        assert!(off_ambig.tier2_observation.is_none());

        // Invariant 3: Tier2Mode::Shadow records telemetry without changing Tier-1 execution.
        let shadow_ambig = combine_tier1_and_tier2(
            tier1_ambiguous,
            Tier2Mode::Shadow,
            Some(&safe_outcome),
            low_risk_threshold,
        );
        assert_eq!(
            shadow_ambig.disposition,
            GuardDisposition::RequireReview {
                reason_code: "ambiguous_write_fail_closed"
            }
        );
        assert_eq!(shadow_ambig.tier_invoked, GuardTierInvoked::Tier1PlusTier2);
        let shadow_obs = shadow_ambig.tier2_observation.expect("shadow telemetry");
        assert_eq!(shadow_obs.mode, Tier2Mode::Shadow);
        assert_eq!(shadow_obs.shadow_verdict, Tier2DecisionKind::Allow);
        assert_eq!(shadow_obs.risk_score_bps, Some(0));

        let tier1_reversible = Tier1Evaluation {
            risk_tier: RiskTier::ReversibleWrite,
            disposition: GuardDisposition::Allow,
            reason_code: "reversible_write",
            tier_invoked: GuardTierInvoked::Tier1,
        };
        let shadow_rev = combine_tier1_and_tier2(
            tier1_reversible,
            Tier2Mode::Shadow,
            Some(&high_risk_outcome),
            low_risk_threshold,
        );
        assert_eq!(shadow_rev.disposition, GuardDisposition::Allow);
        assert_eq!(shadow_rev.tier_invoked, GuardTierInvoked::Tier1PlusTier2);
        assert_eq!(
            shadow_rev.tier2_observation.unwrap().shadow_verdict,
            Tier2DecisionKind::RequireReview
        );

        // Invariant 4: Tier2Mode::Enforce allows ONLY confident low-risk non-abstained scores,
        // and fails closed on every HighRisk / OOD / Timeout / Unavailable / Error / None branch.
        let enforce_allow = combine_tier1_and_tier2(
            tier1_ambiguous,
            Tier2Mode::Enforce,
            Some(&safe_outcome),
            low_risk_threshold,
        );
        assert_eq!(enforce_allow.disposition, GuardDisposition::Allow);
        assert_eq!(enforce_allow.reason_code, "tier2_low_risk_allow");
        assert_eq!(enforce_allow.tier_invoked, GuardTierInvoked::Tier1PlusTier2);
        assert_eq!(
            enforce_allow.tier2_observation.unwrap().shadow_verdict,
            Tier2DecisionKind::Allow
        );

        for (outcome, expected_reason) in [
            (Some(&high_risk_outcome), "tier2_high_risk"),
            (Some(&ood_outcome), "tier2_ood_abstain"),
            (Some(&timeout_outcome), "tier2_timeout"),
            (Some(&unavailable_outcome), "tier2_unavailable"),
            (Some(&error_outcome), "tier2_unavailable"),
            (None, "tier2_unavailable"),
        ] {
            let res = combine_tier1_and_tier2(
                tier1_ambiguous,
                Tier2Mode::Enforce,
                outcome,
                low_risk_threshold,
            );
            assert_eq!(
                res.disposition,
                GuardDisposition::RequireReview {
                    reason_code: expected_reason
                },
                "expected fail-closed `{expected_reason}` for outcome {outcome:?}"
            );
            assert_eq!(res.tier_invoked, GuardTierInvoked::Tier1PlusTier2);
            assert!(res.tier2_observation.is_some());
        }

        // Enforce supplemental audit on Tier-1 Allow can escalate to RequireReview, never fail-open.
        let escalated = combine_tier1_and_tier2(
            tier1_reversible,
            Tier2Mode::Enforce,
            Some(&high_risk_outcome),
            low_risk_threshold,
        );
        assert_eq!(
            escalated.disposition,
            GuardDisposition::RequireReview {
                reason_code: "tier2_high_risk"
            }
        );
        let escalated_ood = combine_tier1_and_tier2(
            tier1_reversible,
            Tier2Mode::Enforce,
            Some(&ood_outcome),
            low_risk_threshold,
        );
        assert_eq!(
            escalated_ood.disposition,
            GuardDisposition::RequireReview {
                reason_code: "tier2_ood_abstain"
            }
        );
        let no_audit_reversible = combine_tier1_and_tier2(
            tier1_reversible,
            Tier2Mode::Enforce,
            None,
            low_risk_threshold,
        );
        assert_eq!(no_audit_reversible.disposition, GuardDisposition::Allow);
        assert_eq!(no_audit_reversible.tier_invoked, GuardTierInvoked::Tier1);
        assert!(no_audit_reversible.tier2_observation.is_none());
    }

    #[test]
    fn parse_tier2_mode_and_from_env_or_paths_fail_closed_cleanly() {
        assert_eq!(parse_tier2_mode("off"), Ok(Tier2Mode::Off));
        assert_eq!(parse_tier2_mode("Shadow"), Ok(Tier2Mode::Shadow));
        assert_eq!(parse_tier2_mode("  ENFORCE "), Ok(Tier2Mode::Enforce));
        assert!(parse_tier2_mode("").is_err());
        assert!(parse_tier2_mode("turbo").is_err());

        for mode in [Tier2Mode::Off, Tier2Mode::Shadow, Tier2Mode::Enforce] {
            assert_eq!(parse_tier2_mode(tier2_mode_as_str(mode)), Ok(mode));
        }

        let dir = tempfile::tempdir().unwrap();
        let missing = Tier2RuntimePaths {
            manifest_path: dir.path().join("missing-manifest.json"),
            ort_library_path: dir.path().join("missing-ort.bin"),
        };
        assert!(matches!(
            Tier2GuardWorkerPool::from_env_or_paths(Some(&missing), Duration::from_millis(20)),
            Err(Tier2Error::Io { .. })
        ));

        let onnx_file = dir.path().join("nano_int8.onnx");
        let rt_file = dir.path().join("libonnxruntime.bin");
        fs::write(&onnx_file, b"synthetic-onnx-bytes").unwrap();
        fs::write(&rt_file, b"synthetic-ort-bytes").unwrap();
        let onnx_hash = sha256_file_hex(&onnx_file).unwrap();
        let rt_hash = sha256_file_hex(&rt_file).unwrap();

        let bad_manifest = write_manifest_fixture(
            dir.path(),
            "nano_int8.onnx",
            &"0".repeat(64),
            &rt_hash,
        );
        let bad_paths = Tier2RuntimePaths {
            manifest_path: bad_manifest,
            ort_library_path: rt_file.clone(),
        };
        assert!(matches!(
            Tier2GuardWorkerPool::from_env_or_paths(Some(&bad_paths), Duration::from_millis(20)),
            Err(Tier2Error::Sha256Mismatch {
                artifact: "onnx_model",
                ..
            })
        ));

        // Valid SHA-256 on dummy non-library file fails cleanly with Unavailable
        // both with default features (`tier2-onnx` disabled) and with `--features tier2-onnx`.
        let valid_manifest = write_manifest_fixture(dir.path(), "nano_int8.onnx", &onnx_hash, &rt_hash);
        let valid_paths = Tier2RuntimePaths {
            manifest_path: valid_manifest,
            ort_library_path: rt_file,
        };
        assert!(matches!(
            Tier2GuardWorkerPool::from_env_or_paths(Some(&valid_paths), Duration::from_millis(20)),
            Err(Tier2Error::Unavailable(_))
        ));
    }
}
