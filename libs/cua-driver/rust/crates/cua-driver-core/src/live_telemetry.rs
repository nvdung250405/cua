// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Zero-PII wide-event telemetry types and opt-in non-blocking JSONL sink
//! shared across live observation, guardrails, and benchmarks.
//!
//! Compile-time zero-PII invariant: none of [`LiveMarksUs`], [`LiveOutcomeMeta`],
//! or [`LiveWideEvent`] contain free-form `String` fields, so user inputs,
//! application text, raw OS error messages, or image bytes cannot enter wide
//! events by construction.

use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, OnceLock};
use std::time::{Duration, Instant};

/// Environment variable that enables the opt-in JSONL telemetry sink.
/// When unset or empty/whitespace, zero I/O is performed and no writer thread
/// is spawned.
pub const TELEMETRY_JSONL_ENV: &str = "CUA_DRIVER_TELEMETRY_JSONL";

/// Schema version for serialized [`LiveWideEvent`] JSONL records.
pub const LIVE_WIDE_EVENT_SCHEMA_VERSION: u32 = 1;

const SINK_QUEUE_CAPACITY: usize = 256;

/// Compute the signed microsecond offset of `at` relative to `origin`.
///
/// Never panics even when `at < origin` (for example, a preview frame captured
/// while the model was thinking before the live turn began).
pub fn signed_offset_us(origin: Instant, at: Instant) -> i64 {
    if at < origin {
        let delta = origin.saturating_duration_since(at).as_micros();
        -(i64::try_from(delta).unwrap_or(i64::MAX))
    } else {
        let delta = at.saturating_duration_since(origin).as_micros();
        i64::try_from(delta).unwrap_or(i64::MAX)
    }
}

/// Monotonic microsecond marks (`t0..t7`) relative to the turn admission
/// instant (`Journal::start`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveMarksUs {
    /// `t0`: OS capture callback or preview sample received. May be negative
    /// when captured before the turn began.
    pub frame_captured_us: Option<i64>,
    /// `t1`: Frame/delta enqueued into the preview/media ring.
    pub media_enqueued_us: Option<i64>,
    /// `t2`: Optional client-adapter mark for first model token/action signal.
    pub model_first_token_us: Option<i64>,
    /// `t3`: Live turn/batch admitted (`0` at `Journal::new`).
    pub action_admitted_us: Option<i64>,
    /// `t4`: Tier-1/Tier-2 guardrail policy evaluation completed (Phase 2A/2B slot).
    pub policy_checked_us: Option<i64>,
    /// `t5`: `ReviewPause` resolved by user or timeout (Phase 2A slot).
    pub review_resolved_us: Option<i64>,
    /// `t6`: OS input dispatch call returned.
    pub os_dispatched_us: Option<i64>,
    /// `t7`: First post-dispatch UI repaint/frame observed in this turn.
    pub ui_repainted_us: Option<i64>,
}

/// Session execution profile reported on a wide event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveProfile {
    #[default]
    TurnBased,
    RealtimeCopilot,
}

/// Operating system family reported on a wide event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveOs {
    Macos,
    Windows,
    Linux,
    Other,
}

impl LiveOs {
    /// Return the compiled host OS family.
    pub const fn current() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::Macos
        }
        #[cfg(target_os = "windows")]
        {
            Self::Windows
        }
        #[cfg(target_os = "linux")]
        {
            Self::Linux
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            Self::Other
        }
    }
}

/// Capture backend family mapped from `Camera::backend`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureBackend {
    Sck,
    Wgc,
    Xdamage,
    Sampled,
    Other,
}

impl CaptureBackend {
    /// Classify a static camera backend identifier without echoing arbitrary text.
    pub fn from_camera_backend(name: &str) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("screencapturekit") || lower == "sck" {
            Self::Sck
        } else if lower.contains("wgc") || lower.contains("graphics.capture") {
            Self::Wgc
        } else if lower.contains("xdamage") {
            Self::Xdamage
        } else if lower == "sampled" {
            Self::Sampled
        } else {
            Self::Other
        }
    }
}

/// Deterministic action risk tier (slot for Phase 2A/2B).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskTier {
    ReadOnly,
    ReversibleWrite,
    AmbiguousWrite,
    IrreversibleWrite,
}

/// Highest guardrail tier invoked for this turn (slot for Phase 2A/2B).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardTierInvoked {
    #[default]
    None,
    Tier1,
    Tier1PlusTier2,
}

/// Final guardrail decision for this turn (slot for Phase 2A/2B).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardVerdict {
    Allow,
    ReviewConfirmed,
    ReviewRejected,
    Blocked,
}

/// Capture-exclusion status of overlay windows during capture (slot for Phase 1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayExclusionStatus {
    Clean,
    #[default]
    NotPresent,
    NotExcluded,
}

/// Zero-PII safety, arbitration, overlay, and media-drop outcome metadata.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveOutcomeMeta {
    pub risk_tier: Option<RiskTier>,
    pub guard_tier_invoked: GuardTierInvoked,
    pub guard_verdict: Option<GuardVerdict>,
    pub user_takeover_triggered: bool,
    pub takeover_latency_us: Option<u64>,
    pub overlay_exclusion_status: OverlayExclusionStatus,
    pub dropped_preview_frames: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier2: Option<cua_driver_contract::Tier2ShadowObservation>,
}

/// Flat, zero-PII wide event emitted as one JSONL line when
/// [`TELEMETRY_JSONL_ENV`] is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveWideEvent {
    pub schema_version: u32,
    pub profile: LiveProfile,
    pub os: LiveOs,
    pub capture_backend: Option<CaptureBackend>,
    pub view: Option<u64>,
    pub window: Option<u64>,
    pub requested: usize,
    pub attempted: usize,
    pub completed: usize,
    pub unattempted: usize,
    pub missing_receipt: bool,
    pub is_error: bool,
    pub duration_ms: u64,
    pub marks_us: LiveMarksUs,
    pub outcome: LiveOutcomeMeta,
}

/// Parse an environment value into a telemetry output path.
/// Returns `None` when unset, empty, or whitespace-only.
pub fn resolve_telemetry_jsonl_path(value: Option<&OsStr>) -> Option<PathBuf> {
    let raw = value?;
    if raw.is_empty() {
        return None;
    }
    if let Some(s) = raw.to_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    Some(PathBuf::from(raw))
}

/// Read [`TELEMETRY_JSONL_ENV`] from the current process environment.
pub fn telemetry_jsonl_path_from_env() -> Option<PathBuf> {
    resolve_telemetry_jsonl_path(std::env::var_os(TELEMETRY_JSONL_ENV).as_deref())
}

enum SinkCommand {
    Write { path: PathBuf, line: String },
    Flush(mpsc::SyncSender<()>),
}

struct TelemetrySink {
    tx: mpsc::SyncSender<SinkCommand>,
}

impl TelemetrySink {
    fn spawn() -> Self {
        let (tx, rx) = mpsc::sync_channel::<SinkCommand>(SINK_QUEUE_CAPACITY);
        let _ = std::thread::Builder::new()
            .name("cua-live-telemetry".into())
            .spawn(move || {
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        SinkCommand::Write { path, line } => {
                            write_jsonl_best_effort(&path, &line);
                        }
                        SinkCommand::Flush(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            });
        Self { tx }
    }

    fn try_emit(&self, path: PathBuf, event: &LiveWideEvent) {
        if let Ok(line) = serde_json::to_string(event) {
            let _ = self.tx.try_send(SinkCommand::Write { path, line });
        }
    }

    fn flush(&self, timeout: Duration) -> bool {
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        if self.tx.send(SinkCommand::Flush(ack_tx)).is_err() {
            return false;
        }
        ack_rx.recv_timeout(timeout).is_ok()
    }
}

fn write_jsonl_best_effort(path: &Path, line: &str) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{line}");
        let _ = file.flush();
    }
}

static SINK: OnceLock<TelemetrySink> = OnceLock::new();

/// Best-effort, non-blocking emission of a [`LiveWideEvent`] to `path`.
///
/// Spawns the background writer thread lazily on first use and drops events
/// silently if the bounded queue is full or disk I/O fails.
pub fn emit_wide_event_to_path(path: PathBuf, event: &LiveWideEvent) {
    SINK.get_or_init(TelemetrySink::spawn).try_emit(path, event);
}

/// Emit a [`LiveWideEvent`] only when [`TELEMETRY_JSONL_ENV`] is set and non-empty.
/// Performs zero I/O and spawns no thread when disabled.
pub fn emit_wide_event_if_enabled(event: &LiveWideEvent) {
    if let Some(path) = telemetry_jsonl_path_from_env() {
        emit_wide_event_to_path(path, event);
    }
}

/// Wait for all currently queued wide events to flush to disk (no-op returning
/// `true` when the sink has never been initialized).
pub fn flush_telemetry_sink(timeout: Duration) -> bool {
    match SINK.get() {
        Some(sink) => sink.flush(timeout),
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_offset_us_supports_negative_zero_and_positive_deltas_without_panic() {
        let base = Instant::now();
        let later = base + Duration::from_micros(12_345);
        assert_eq!(signed_offset_us(base, base), 0);
        assert_eq!(signed_offset_us(base, later), 12_345);
        assert_eq!(signed_offset_us(later, base), -12_345);
    }

    #[test]
    fn resolve_jsonl_path_treats_unset_and_blank_as_disabled() {
        assert_eq!(resolve_telemetry_jsonl_path(None), None);
        assert_eq!(resolve_telemetry_jsonl_path(Some(OsStr::new(""))), None);
        assert_eq!(resolve_telemetry_jsonl_path(Some(OsStr::new("   \t\n"))), None);
        assert_eq!(
            resolve_telemetry_jsonl_path(Some(OsStr::new(" /tmp/cua-events.jsonl "))),
            Some(PathBuf::from("/tmp/cua-events.jsonl"))
        );
    }

    #[test]
    fn capture_backend_classifies_known_and_unknown_identifiers() {
        assert_eq!(CaptureBackend::from_camera_backend("ScreenCaptureKit"), CaptureBackend::Sck);
        assert_eq!(CaptureBackend::from_camera_backend("sck"), CaptureBackend::Sck);
        assert_eq!(CaptureBackend::from_camera_backend("WGC"), CaptureBackend::Wgc);
        assert_eq!(CaptureBackend::from_camera_backend("XDamage"), CaptureBackend::Xdamage);
        assert_eq!(CaptureBackend::from_camera_backend("sampled"), CaptureBackend::Sampled);
        assert_eq!(
            CaptureBackend::from_camera_backend("arbitrary secret string"),
            CaptureBackend::Other
        );
    }

    #[test]
    fn wide_event_roundtrips_and_opt_in_sink_writes_valid_jsonl() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("telemetry.jsonl");
        let event = LiveWideEvent {
            schema_version: LIVE_WIDE_EVENT_SCHEMA_VERSION,
            profile: LiveProfile::TurnBased,
            os: LiveOs::current(),
            capture_backend: Some(CaptureBackend::Wgc),
            view: Some(7),
            window: Some(99),
            requested: 2,
            attempted: 2,
            completed: 2,
            unattempted: 0,
            missing_receipt: false,
            is_error: false,
            duration_ms: 42,
            marks_us: LiveMarksUs {
                frame_captured_us: Some(-250_000),
                media_enqueued_us: Some(-248_000),
                model_first_token_us: None,
                action_admitted_us: Some(0),
                policy_checked_us: None,
                review_resolved_us: None,
                os_dispatched_us: Some(15_000),
                ui_repainted_us: Some(38_000),
            },
            outcome: LiveOutcomeMeta::default(),
        };

        emit_wide_event_to_path(path.clone(), &event);
        assert!(flush_telemetry_sink(Duration::from_secs(2)));

        let content = fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 1);
        let decoded: LiveWideEvent = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(decoded, event);
    }

    #[test]
    fn sink_errors_are_best_effort_and_never_panic() {
        let dir = tempfile::tempdir().unwrap();
        // Passing an existing directory path as the output file forces an open error.
        let event = LiveWideEvent {
            schema_version: LIVE_WIDE_EVENT_SCHEMA_VERSION,
            profile: LiveProfile::TurnBased,
            os: LiveOs::current(),
            capture_backend: None,
            view: None,
            window: None,
            requested: 0,
            attempted: 0,
            completed: 0,
            unattempted: 0,
            missing_receipt: false,
            is_error: false,
            duration_ms: 0,
            marks_us: LiveMarksUs::default(),
            outcome: LiveOutcomeMeta::default(),
        };
        emit_wide_event_to_path(dir.path().to_path_buf(), &event);
        assert!(flush_telemetry_sink(Duration::from_secs(2)));
    }

    #[test]
    fn live_outcome_meta_omits_tier2_when_none_and_roundtrips_when_present() {
        use cua_driver_contract::{
            Tier2DecisionKind, Tier2Mode, Tier2Score, Tier2ShadowObservation,
        };

        let default_outcome = LiveOutcomeMeta::default();
        let default_json = serde_json::to_value(default_outcome).unwrap();
        assert!(
            default_json.get("tier2").is_none(),
            "tier2 key must be omitted when None for Phase 0-2A wire compatibility"
        );
        let decoded_default: LiveOutcomeMeta = serde_json::from_value(default_json).unwrap();
        assert_eq!(decoded_default, default_outcome);

        let event_without_tier2 = LiveWideEvent {
            schema_version: LIVE_WIDE_EVENT_SCHEMA_VERSION,
            profile: LiveProfile::TurnBased,
            os: LiveOs::current(),
            capture_backend: None,
            view: Some(1),
            window: Some(2),
            requested: 1,
            attempted: 1,
            completed: 1,
            unattempted: 0,
            missing_receipt: false,
            is_error: false,
            duration_ms: 5,
            marks_us: LiveMarksUs::default(),
            outcome: LiveOutcomeMeta::default(),
        };
        let encoded_without = serde_json::to_value(event_without_tier2).unwrap();
        assert!(encoded_without["outcome"].get("tier2").is_none());

        let obs = Tier2ShadowObservation::from_score(
            Tier2Mode::Shadow,
            Tier2DecisionKind::Allow,
            &Tier2Score {
                risk_score: 0.12,
                confidence: 0.88,
                entropy: 0.36,
                abstained: false,
                latency_us: 4_200,
            },
        );
        let outcome_with_tier2 = LiveOutcomeMeta {
            risk_tier: Some(RiskTier::AmbiguousWrite),
            guard_tier_invoked: GuardTierInvoked::Tier1PlusTier2,
            guard_verdict: Some(GuardVerdict::ReviewConfirmed),
            tier2: Some(obs),
            ..LiveOutcomeMeta::default()
        };
        let encoded_with = serde_json::to_value(outcome_with_tier2).unwrap();
        assert_eq!(encoded_with["tier2"]["mode"], serde_json::json!("shadow"));
        assert_eq!(encoded_with["tier2"]["risk_score_bps"], serde_json::json!(1_200));
        assert_eq!(encoded_with["tier2"]["confidence_bps"], serde_json::json!(8_800));
        assert_eq!(encoded_with["tier2"]["score_bucket"], serde_json::json!(1));
        assert_eq!(encoded_with["tier2"]["latency_us"], serde_json::json!(4_200));
        assert_eq!(encoded_with["tier2"]["shadow_verdict"], serde_json::json!("allow"));
        assert_eq!(encoded_with["tier2"]["ood_abstain"], serde_json::json!(false));
        let decoded_with: LiveOutcomeMeta = serde_json::from_value(encoded_with).unwrap();
        assert_eq!(decoded_with, outcome_with_tier2);

        let event_with_tier2 = LiveWideEvent {
            outcome: outcome_with_tier2,
            ..event_without_tier2
        };
        let decoded_event: LiveWideEvent =
            serde_json::from_value(serde_json::to_value(event_with_tier2).unwrap()).unwrap();
        assert_eq!(decoded_event, event_with_tier2);
    }
}
