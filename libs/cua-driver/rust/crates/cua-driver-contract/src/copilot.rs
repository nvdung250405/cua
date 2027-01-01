// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Transport-neutral contracts for the Phase 1 `--profile copilot` packed live
//! surface (`overlay`, `actuation_profile`, and `user_takeover`).
//!
//! These types deliberately stay out of [`crate::manifest`] and the stable C
//! ABI header (`cua_driver_abi.h`) so legacy portable SDK contracts, the
//! default packed MCP surface (`apps`, `browser`, `computer`), and retired
//! cursor-settings checks remain unchanged (FF-2).

use schemars::{json_schema, JsonSchema, Schema, SchemaGenerator};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;

/// Maximum annotations admitted in a single `overlay` tool call.
pub const MAX_OVERLAY_ANNOTATIONS: usize = 16;
/// Maximum character count of an annotation identifier.
pub const MAX_OVERLAY_ANNOTATION_ID_CHARS: usize = 64;
/// Maximum character count of an annotation label.
pub const MAX_OVERLAY_LABEL_CHARS: usize = 120;
/// Maximum character count of a `hud_text` message.
pub const MAX_OVERLAY_HUD_TEXT_CHARS: usize = 240;

pub const MIN_ANNOTATION_TTL_MS: u32 = 250;
pub const MAX_ANNOTATION_TTL_MS: u32 = 30_000;
pub const DEFAULT_ANNOTATION_TTL_MS: u32 = 4_000;

pub const MIN_HUD_TTL_MS: u32 = 500;
pub const MAX_HUD_TTL_MS: u32 = 30_000;
pub const DEFAULT_HUD_TTL_MS: u32 = 5_000;

/// ADR-003 locked Global Kill-Switch defaults (remappable via config).
/// `ctrl+shift+esc` is forbidden on Windows because it collides with Task Manager.
pub const DEFAULT_KILL_SWITCH_WINDOWS: &str = "ctrl+alt+x";
pub const DEFAULT_KILL_SWITCH_MACOS: &str = "cmd+option+x";
pub const DEFAULT_KILL_SWITCH_LINUX: &str = "ctrl+alt+x";
pub const FORBIDDEN_WINDOWS_DEFAULT_KILL_SWITCH: &str = "ctrl+shift+esc";

pub const DEFAULT_MOUSE_THRESHOLD_PX: u16 = 8;
pub const MIN_MOUSE_THRESHOLD_PX: u16 = 1;
pub const MAX_MOUSE_THRESHOLD_PX: u16 = 64;

/// Phase 2A/2B guardrail and `ReviewPause` contract bounds (ADR-002).
pub const DEFAULT_TIER2_TIMEOUT_MS: u64 = 20;
pub const MIN_TIER2_TIMEOUT_MS: u64 = 1;
pub const MAX_TIER2_TIMEOUT_MS: u64 = 100;

pub const DEFAULT_REVIEW_TIMEOUT_MS: u64 = 15_000;
pub const MIN_REVIEW_TIMEOUT_MS: u64 = 1_000;
pub const MAX_REVIEW_TIMEOUT_MS: u64 = 120_000;

pub const MAX_POLICY_PATTERNS: usize = 128;
pub const MAX_POLICY_PATTERN_CHARS: usize = 128;
pub const MAX_REVIEW_ID_CHARS: usize = 64;
pub const MAX_REVIEW_SUMMARY_CHARS: usize = 160;

/// Phase 2B Tier-2 (`CUA-S1-Nano` ONNX INT8) manifest & calibration bounds (ADR-002).
pub const TIER2_MANIFEST_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_TIER2_MAX_SEQ_BYTES: usize = 256;
pub const MAX_TIER2_MAX_SEQ_BYTES: usize = 1024;
pub const DEFAULT_TIER2_MAX_OPTION_BYTES: usize = 96;
pub const MAX_TIER2_MAX_OPTION_BYTES: usize = 256;
pub const DEFAULT_TIER2_INTRA_THREADS: usize = 1;
pub const MAX_TIER2_INTRA_THREADS: usize = 16;
pub const DEFAULT_TIER2_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_TIER2_LOW_RISK_THRESHOLD: f32 = 0.25;
pub const DEFAULT_TIER2_MIN_CONFIDENCE: f32 = 0.70;
pub const DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD: f32 = 0.50;
pub const MAX_TIER2_MANIFEST_TEXT_CHARS: usize = 128;
pub const MAX_TIER2_MANIFEST_PATH_CHARS: usize = 256;

/// Default irreversible action labels classified as `IrreversibleWrite` by the
/// Tier-1 deterministic guardrail engine.
pub const DEFAULT_IRREVERSIBLE_LABEL_PATTERNS: &[&str] = &[
    "send",
    "delete",
    "remove",
    "pay",
    "transfer",
    "merge",
    "approve",
    "submit",
    "purchase",
    "destroy",
    "reset",
    "wipe",
    "format",
    "publish",
    "confirm order",
    "wire",
    "sign out",
    "revoke",
    "drop",
];

/// Default terminal/shell process names matched as sensitive contexts.
pub const DEFAULT_SENSITIVE_TERMINAL_PATTERNS: &[&str] = &[
    "cmd",
    "powershell",
    "pwsh",
    "wt",
    "bash",
    "zsh",
    "terminal",
    "iterm2",
    "wezterm",
    "alacritty",
    "kitty",
];

/// Default password-manager process names matched as sensitive contexts.
pub const DEFAULT_SENSITIVE_PASSWORD_MANAGER_PATTERNS: &[&str] = &[
    "1password",
    "bitwarden",
    "keepass",
    "keychain",
];

/// Default browser URL/host tokens matched as sensitive contexts.
pub const DEFAULT_SENSITIVE_URL_PATTERNS: &[&str] = &[
    "bank",
    "checkout",
    "billing",
    "oauth",
    "admin",
    "console.aws",
    "dash.cloudflare",
];

/// Validation error emitted when a copilot contract payload violates a bound
/// or ADR invariant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopilotContractError {
    pub field: &'static str,
    pub message: String,
}

impl CopilotContractError {
    pub fn new(field: &'static str, message: impl Into<String>) -> Self {
        Self {
            field,
            message: message.into(),
        }
    }
}

impl fmt::Display for CopilotContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.field, self.message)
    }
}

impl std::error::Error for CopilotContractError {}

/// Operating mode of the `overlay` surface.
///
/// In `Guide` mode, `cua-driver-live` hard-locks all OS input actions before
/// reaching the SDK and allows only observation and visual guidance.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum OverlayMode {
    #[default]
    Act,
    Guide,
}

/// Visual primitive rendered for one annotation item.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum OverlayShape {
    Box,
    Circle,
    Arrow,
    Highlight,
}

/// Semantic tone controlling annotation stroke/fill palette.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum OverlayTone {
    #[default]
    Info,
    Focus,
    Warning,
    Danger,
}

/// Screen placement of the click-through HUD banner.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum OverlayHudPlacement {
    #[default]
    TopCenter,
    BottomCenter,
    NearTarget,
}

/// Where an annotation is anchored: either an accessibility `element_token`
/// from the active snapshot or an explicit desktop rectangle `[x, y, width, height]`.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(untagged)]
pub enum OverlayAnchor {
    ElementToken { element_token: String },
    Rect { rect: [f64; 4] },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OverlayAnchorWire {
    element_token: Option<String>,
    rect: Option<[f64; 4]>,
}

impl<'de> Deserialize<'de> for OverlayAnchor {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = OverlayAnchorWire::deserialize(deserializer)?;
        match (wire.element_token, wire.rect) {
            (Some(element_token), None) => Ok(Self::ElementToken { element_token }),
            (None, Some(rect)) => Ok(Self::Rect { rect }),
            (Some(_), Some(_)) => Err(serde::de::Error::custom(
                "anchor must specify exactly one of `element_token` or `rect`, not both",
            )),
            (None, None) => Err(serde::de::Error::custom(
                "anchor must specify either `element_token` or `rect`",
            )),
        }
    }
}

impl JsonSchema for OverlayAnchor {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("OverlayAnchor")
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "oneOf": [
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["element_token"],
                    "properties": {
                        "element_token": { "type": "string", "minLength": 1 }
                    }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["rect"],
                    "properties": {
                        "rect": {
                            "type": "array",
                            "items": { "type": "number" },
                            "minItems": 4,
                            "maxItems": 4
                        }
                    }
                }
            ]
        })
    }
}

const fn default_annotation_ttl_ms() -> u32 {
    DEFAULT_ANNOTATION_TTL_MS
}

const fn default_hud_ttl_ms() -> u32 {
    DEFAULT_HUD_TTL_MS
}

const fn default_true() -> bool {
    true
}

const fn default_mouse_threshold_px() -> u16 {
    DEFAULT_MOUSE_THRESHOLD_PX
}

fn default_kill_switch_windows() -> String {
    DEFAULT_KILL_SWITCH_WINDOWS.to_owned()
}

fn default_kill_switch_macos() -> String {
    DEFAULT_KILL_SWITCH_MACOS.to_owned()
}

fn default_kill_switch_linux() -> String {
    DEFAULT_KILL_SWITCH_LINUX.to_owned()
}

/// One visual annotation item drawn by `cursor-overlay`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OverlayAnnotationInput {
    pub id: String,
    pub shape: OverlayShape,
    pub anchor: OverlayAnchor,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default)]
    pub tone: OverlayTone,
    #[serde(default = "default_annotation_ttl_ms")]
    pub ttl_ms: u32,
}

impl OverlayAnnotationInput {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if self.id.trim().is_empty() {
            return Err(CopilotContractError::new(
                "annotate.id",
                "annotation id must not be empty",
            ));
        }
        if self.id.chars().count() > MAX_OVERLAY_ANNOTATION_ID_CHARS {
            return Err(CopilotContractError::new(
                "annotate.id",
                format!("annotation id exceeds {MAX_OVERLAY_ANNOTATION_ID_CHARS} characters"),
            ));
        }
        match &self.anchor {
            OverlayAnchor::ElementToken { element_token } => {
                if element_token.trim().is_empty() {
                    return Err(CopilotContractError::new(
                        "annotate.anchor.element_token",
                        "element_token must not be empty",
                    ));
                }
            }
            OverlayAnchor::Rect { rect } => {
                let [x, y, w, h] = *rect;
                if ![x, y, w, h].into_iter().all(f64::is_finite) {
                    return Err(CopilotContractError::new(
                        "annotate.anchor.rect",
                        "rect coordinates and dimensions must be finite numbers",
                    ));
                }
                if w <= 0.0 || h <= 0.0 {
                    return Err(CopilotContractError::new(
                        "annotate.anchor.rect",
                        "rect width and height must be positive",
                    ));
                }
            }
        }
        if let Some(label) = &self.label {
            if label.chars().count() > MAX_OVERLAY_LABEL_CHARS {
                return Err(CopilotContractError::new(
                    "annotate.label",
                    format!("annotation label exceeds {MAX_OVERLAY_LABEL_CHARS} characters"),
                ));
            }
        }
        if !(MIN_ANNOTATION_TTL_MS..=MAX_ANNOTATION_TTL_MS).contains(&self.ttl_ms) {
            return Err(CopilotContractError::new(
                "annotate.ttl_ms",
                format!(
                    "annotation ttl_ms must be between {MIN_ANNOTATION_TTL_MS} and {MAX_ANNOTATION_TTL_MS}"
                ),
            ));
        }
        Ok(())
    }
}

/// Click-through floating status or guidance banner.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OverlayHudTextInput {
    pub text: String,
    #[serde(default)]
    pub placement: OverlayHudPlacement,
    #[serde(default = "default_hud_ttl_ms")]
    pub ttl_ms: u32,
}

impl OverlayHudTextInput {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if self.text.trim().is_empty() {
            return Err(CopilotContractError::new(
                "hud_text.text",
                "hud_text.text must not be empty",
            ));
        }
        if self.text.chars().count() > MAX_OVERLAY_HUD_TEXT_CHARS {
            return Err(CopilotContractError::new(
                "hud_text.text",
                format!("hud_text.text exceeds {MAX_OVERLAY_HUD_TEXT_CHARS} characters"),
            ));
        }
        if !(MIN_HUD_TTL_MS..=MAX_HUD_TTL_MS).contains(&self.ttl_ms) {
            return Err(CopilotContractError::new(
                "hud_text.ttl_ms",
                format!("hud_text.ttl_ms must be between {MIN_HUD_TTL_MS} and {MAX_HUD_TTL_MS}"),
            ));
        }
        Ok(())
    }
}

/// Typed input for the `--profile copilot` `overlay` tool.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OverlayInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<OverlayMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotate: Option<Vec<OverlayAnnotationInput>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hud_text: Option<OverlayHudTextInput>,
    #[serde(default)]
    pub clear: bool,
}

impl OverlayInput {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if let Some(annotations) = &self.annotate {
            if annotations.len() > MAX_OVERLAY_ANNOTATIONS {
                return Err(CopilotContractError::new(
                    "annotate",
                    format!("at most {MAX_OVERLAY_ANNOTATIONS} annotations are allowed per call"),
                ));
            }
            let mut seen_ids = BTreeSet::new();
            for annotation in annotations {
                annotation.validate()?;
                if !seen_ids.insert(annotation.id.as_str()) {
                    return Err(CopilotContractError::new(
                        "annotate.id",
                        format!("duplicate annotation id `{}`", annotation.id),
                    ));
                }
            }
        }
        if let Some(hud) = &self.hud_text {
            hud.validate()?;
        }
        Ok(())
    }
}

/// Structured result emitted by the `overlay` tool.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OverlayOutput {
    pub mode: OverlayMode,
    pub active_annotations: usize,
    pub hud_active: bool,
    pub capture_exclusion_supported: bool,
}

/// Canonical JSON Schema advertised for the `overlay` tool under `--profile copilot`.
pub fn overlay_tool_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "session": { "type": "string" },
            "mode": { "type": "string", "enum": ["act", "guide"] },
            "annotate": {
                "type": "array",
                "maxItems": MAX_OVERLAY_ANNOTATIONS,
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id", "shape", "anchor"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": MAX_OVERLAY_ANNOTATION_ID_CHARS
                        },
                        "shape": {
                            "type": "string",
                            "enum": ["box", "circle", "arrow", "highlight"]
                        },
                        "anchor": {
                            "oneOf": [
                                {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["element_token"],
                                    "properties": {
                                        "element_token": {
                                            "type": "string",
                                            "minLength": 1
                                        }
                                    }
                                },
                                {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["rect"],
                                    "properties": {
                                        "rect": {
                                            "type": "array",
                                            "items": { "type": "number" },
                                            "minItems": 4,
                                            "maxItems": 4
                                        }
                                    }
                                }
                            ]
                        },
                        "label": {
                            "type": "string",
                            "maxLength": MAX_OVERLAY_LABEL_CHARS
                        },
                        "tone": {
                            "type": "string",
                            "enum": ["info", "focus", "warning", "danger"],
                            "default": "info"
                        },
                        "ttl_ms": {
                            "type": "integer",
                            "minimum": MIN_ANNOTATION_TTL_MS,
                            "maximum": MAX_ANNOTATION_TTL_MS,
                            "default": DEFAULT_ANNOTATION_TTL_MS
                        }
                    }
                }
            },
            "hud_text": {
                "type": "object",
                "additionalProperties": false,
                "required": ["text"],
                "properties": {
                    "text": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_OVERLAY_HUD_TEXT_CHARS
                    },
                    "placement": {
                        "type": "string",
                        "enum": ["top_center", "bottom_center", "near_target"],
                        "default": "top_center"
                    },
                    "ttl_ms": {
                        "type": "integer",
                        "minimum": MIN_HUD_TTL_MS,
                        "maximum": MAX_HUD_TTL_MS,
                        "default": DEFAULT_HUD_TTL_MS
                    }
                }
            },
            "clear": {
                "type": "boolean",
                "default": false
            }
        }
    })
}

/// Execution pacing profile for Co-pilot sessions.
///
/// Deliberately separated from [`crate::SetAgentCursorInput`] and
/// [`crate::StartSessionInput`] so retired `theme` and `motion` cursor fields
/// remain rejected by name.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ActuationProfile {
    Slow,
    #[default]
    Balanced,
    Fast,
}

/// Reason a live turn yielded to the human user.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TakeoverReason {
    UserTakeover,
    ExternalTakeover,
}

/// Physical input class that triggered a takeover yield.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TakeoverTrigger {
    PointerMove,
    PointerButton,
    KeyDown,
    KillSwitch,
}

/// Human-in-the-loop arbitration state of a Co-pilot session.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum SessionArbitrationState {
    #[default]
    Active,
    PausedByUser,
    ReviewPause,
}

/// Normalize a chord string (`" Ctrl + Alt + X "` -> `"ctrl+alt+x"`).
pub fn normalize_kill_switch_binding(raw: &str) -> String {
    raw.split('+')
        .map(|part| part.trim().to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join("+")
}

fn validate_hotkey(field: &'static str, raw: &str) -> Result<Vec<String>, CopilotContractError> {
    if raw.trim().is_empty() {
        return Err(CopilotContractError::new(
            field,
            "kill-switch binding must not be empty",
        ));
    }
    let parts: Vec<String> = raw
        .split('+')
        .map(|part| part.trim().to_ascii_lowercase())
        .collect();
    if parts.iter().any(String::is_empty) {
        return Err(CopilotContractError::new(
            field,
            format!("kill-switch binding `{raw}` contains an empty key token"),
        ));
    }
    Ok(parts)
}

fn is_forbidden_windows_binding(parts: &[String]) -> bool {
    let mut normalized: Vec<&str> = parts.iter().map(String::as_str).collect();
    normalized.sort_unstable();
    normalized == ["ctrl", "esc", "shift"]
}

/// Per-OS Global Kill-Switch chord bindings locked by ADR-003.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct KillSwitchBindings {
    #[serde(default = "default_kill_switch_windows")]
    pub windows: String,
    #[serde(default = "default_kill_switch_macos")]
    pub macos: String,
    #[serde(default = "default_kill_switch_linux")]
    pub linux: String,
    #[serde(default = "default_true")]
    pub remappable: bool,
}

impl Default for KillSwitchBindings {
    fn default() -> Self {
        Self {
            windows: default_kill_switch_windows(),
            macos: default_kill_switch_macos(),
            linux: default_kill_switch_linux(),
            remappable: true,
        }
    }
}

impl KillSwitchBindings {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        let windows_parts = validate_hotkey("kill_switch.windows", &self.windows)?;
        if normalize_kill_switch_binding(&self.windows) == FORBIDDEN_WINDOWS_DEFAULT_KILL_SWITCH
            || is_forbidden_windows_binding(&windows_parts)
        {
            return Err(CopilotContractError::new(
                "kill_switch.windows",
                format!(
                    "`{FORBIDDEN_WINDOWS_DEFAULT_KILL_SWITCH}` collides with Windows Task Manager (ADR-003)"
                ),
            ));
        }
        let _ = validate_hotkey("kill_switch.macos", &self.macos)?;
        let _ = validate_hotkey("kill_switch.linux", &self.linux)?;
        Ok(())
    }
}

/// Session-level configuration for User-First Auto-Yield & HUD-Aware Arbitration.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct UserTakeoverConfig {
    #[serde(default = "default_true")]
    pub auto_yield: bool,
    #[serde(default = "default_mouse_threshold_px")]
    pub mouse_threshold_px: u16,
    #[serde(default = "default_true")]
    pub hud_exempt_during_review: bool,
    #[serde(default)]
    pub kill_switch: KillSwitchBindings,
}

impl Default for UserTakeoverConfig {
    fn default() -> Self {
        Self {
            auto_yield: true,
            mouse_threshold_px: DEFAULT_MOUSE_THRESHOLD_PX,
            hud_exempt_during_review: true,
            kill_switch: KillSwitchBindings::default(),
        }
    }
}

impl UserTakeoverConfig {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if !(MIN_MOUSE_THRESHOLD_PX..=MAX_MOUSE_THRESHOLD_PX).contains(&self.mouse_threshold_px) {
            return Err(CopilotContractError::new(
                "mouse_threshold_px",
                format!(
                    "mouse_threshold_px must be between {MIN_MOUSE_THRESHOLD_PX} and {MAX_MOUSE_THRESHOLD_PX}"
                ),
            ));
        }
        self.kill_switch.validate()
    }
}

/// Notification payload emitted via `notifications/cua/interrupt` on user takeover.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct UserTakeoverInterrupt {
    pub reason: TakeoverReason,
    pub trigger: TakeoverTrigger,
    pub target_epoch: u64,
    pub session_state: SessionArbitrationState,
    pub monotonic_us: u64,
    pub unattempted_actions: usize,
}

/// Operating mode of the optional Tier-2 semantic guardrail (ADR-002).
///
/// Phase 2A locks the default to [`Tier2Mode::Off`] so every ambiguous or
/// irreversible write fails closed directly to `ReviewPause`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Tier2Mode {
    #[default]
    Off,
    Shadow,
    Enforce,
}

/// Fail-closed policy mode when a guardrail check errors or times out.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FailMode {
    #[default]
    ClosedToReview,
}

/// Human resolution choice for a pending `ReviewPause` gate.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ReviewDecision {
    Confirm,
    Reject,
}

/// Contract-level action risk tier mirroring `cua_driver_core::live_telemetry::RiskTier`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum GuardRiskTier {
    ReadOnly,
    ReversibleWrite,
    AmbiguousWrite,
    IrreversibleWrite,
}

/// Rule classifying a sensitive process, password manager, terminal, or URL/host.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SensitiveProcessRule {
    pub name_pattern: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role_filter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_tier: Option<GuardRiskTier>,
}

impl SensitiveProcessRule {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if self.name_pattern.trim().is_empty() {
            return Err(CopilotContractError::new(
                "sensitive_process_rules.name_pattern",
                "name_pattern must not be empty",
            ));
        }
        if self.name_pattern.chars().count() > MAX_POLICY_PATTERN_CHARS {
            return Err(CopilotContractError::new(
                "sensitive_process_rules.name_pattern",
                format!("name_pattern exceeds {MAX_POLICY_PATTERN_CHARS} characters"),
            ));
        }
        if let Some(role) = &self.role_filter {
            if role.trim().is_empty() {
                return Err(CopilotContractError::new(
                    "sensitive_process_rules.role_filter",
                    "role_filter must not be empty when specified",
                ));
            }
            if role.chars().count() > MAX_POLICY_PATTERN_CHARS {
                return Err(CopilotContractError::new(
                    "sensitive_process_rules.role_filter",
                    format!("role_filter exceeds {MAX_POLICY_PATTERN_CHARS} characters"),
                ));
            }
        }
        Ok(())
    }
}

const fn default_tier2_timeout_ms() -> u64 {
    DEFAULT_TIER2_TIMEOUT_MS
}

const fn default_review_timeout_ms() -> u64 {
    DEFAULT_REVIEW_TIMEOUT_MS
}

fn default_irreversible_label_patterns() -> Vec<String> {
    DEFAULT_IRREVERSIBLE_LABEL_PATTERNS
        .iter()
        .map(|pattern| (*pattern).to_owned())
        .collect()
}

fn default_sensitive_process_rules() -> Vec<SensitiveProcessRule> {
    let mut rules = Vec::with_capacity(
        DEFAULT_SENSITIVE_TERMINAL_PATTERNS.len()
            + DEFAULT_SENSITIVE_PASSWORD_MANAGER_PATTERNS.len()
            + DEFAULT_SENSITIVE_URL_PATTERNS.len(),
    );
    for pattern in DEFAULT_SENSITIVE_TERMINAL_PATTERNS {
        rules.push(SensitiveProcessRule {
            name_pattern: (*pattern).to_owned(),
            role_filter: Some("terminal".to_owned()),
            force_tier: None,
        });
    }
    for pattern in DEFAULT_SENSITIVE_PASSWORD_MANAGER_PATTERNS {
        rules.push(SensitiveProcessRule {
            name_pattern: (*pattern).to_owned(),
            role_filter: Some("password_manager".to_owned()),
            force_tier: Some(GuardRiskTier::IrreversibleWrite),
        });
    }
    for pattern in DEFAULT_SENSITIVE_URL_PATTERNS {
        rules.push(SensitiveProcessRule {
            name_pattern: (*pattern).to_owned(),
            role_filter: Some("url".to_owned()),
            force_tier: Some(GuardRiskTier::IrreversibleWrite),
        });
    }
    rules
}

/// Configuration for the Tier-1 deterministic `ActionRiskPolicy` guardrail and
/// `ReviewPause` escalation contract (ADR-002).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ActionRiskPolicyConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_irreversible_label_patterns")]
    pub irreversible_label_patterns: Vec<String>,
    #[serde(default = "default_sensitive_process_rules")]
    pub sensitive_process_rules: Vec<SensitiveProcessRule>,
    #[serde(default)]
    pub tier2_mode: Tier2Mode,
    #[serde(default = "default_tier2_timeout_ms")]
    pub tier2_timeout_ms: u64,
    #[serde(default = "default_review_timeout_ms")]
    pub review_timeout_ms: u64,
    #[serde(default)]
    pub fail_mode: FailMode,
}

impl Default for ActionRiskPolicyConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            irreversible_label_patterns: default_irreversible_label_patterns(),
            sensitive_process_rules: default_sensitive_process_rules(),
            tier2_mode: Tier2Mode::Off,
            tier2_timeout_ms: DEFAULT_TIER2_TIMEOUT_MS,
            review_timeout_ms: DEFAULT_REVIEW_TIMEOUT_MS,
            fail_mode: FailMode::ClosedToReview,
        }
    }
}

impl ActionRiskPolicyConfig {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if !(MIN_TIER2_TIMEOUT_MS..=MAX_TIER2_TIMEOUT_MS).contains(&self.tier2_timeout_ms) {
            return Err(CopilotContractError::new(
                "tier2_timeout_ms",
                format!(
                    "tier2_timeout_ms must be between {MIN_TIER2_TIMEOUT_MS} and {MAX_TIER2_TIMEOUT_MS}"
                ),
            ));
        }
        if !(MIN_REVIEW_TIMEOUT_MS..=MAX_REVIEW_TIMEOUT_MS).contains(&self.review_timeout_ms) {
            return Err(CopilotContractError::new(
                "review_timeout_ms",
                format!(
                    "review_timeout_ms must be between {MIN_REVIEW_TIMEOUT_MS} and {MAX_REVIEW_TIMEOUT_MS}"
                ),
            ));
        }
        if self.enabled && self.irreversible_label_patterns.is_empty() {
            return Err(CopilotContractError::new(
                "irreversible_label_patterns",
                "irreversible_label_patterns must not be empty when policy is enabled (fail-closed)",
            ));
        }
        if self.irreversible_label_patterns.len() > MAX_POLICY_PATTERNS {
            return Err(CopilotContractError::new(
                "irreversible_label_patterns",
                format!("at most {MAX_POLICY_PATTERNS} irreversible label patterns are allowed"),
            ));
        }
        for pattern in &self.irreversible_label_patterns {
            if pattern.trim().is_empty() {
                return Err(CopilotContractError::new(
                    "irreversible_label_patterns",
                    "irreversible label pattern must not be empty",
                ));
            }
            if pattern.chars().count() > MAX_POLICY_PATTERN_CHARS {
                return Err(CopilotContractError::new(
                    "irreversible_label_patterns",
                    format!(
                        "irreversible label pattern exceeds {MAX_POLICY_PATTERN_CHARS} characters"
                    ),
                ));
            }
        }
        if self.sensitive_process_rules.len() > MAX_POLICY_PATTERNS {
            return Err(CopilotContractError::new(
                "sensitive_process_rules",
                format!("at most {MAX_POLICY_PATTERNS} sensitive process rules are allowed"),
            ));
        }
        for rule in &self.sensitive_process_rules {
            rule.validate()?;
        }
        Ok(())
    }
}

/// Prompt payload emitted for a pending `ReviewPause` confirmation gate.
///
/// Zero-PII (FF-3) invariant: `display_summary` is rendered ONLY for human
/// inspection on the local `ReviewPause` HUD and MUST NEVER be written into
/// `_meta["ai.cua/live"]` or `LiveWideEvent` telemetry sinks.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ReviewPromptDescriptor {
    pub review_id: String,
    pub action_kind: String,
    pub risk_tier: GuardRiskTier,
    pub reason_code: String,
    pub expires_in_ms: u64,
    /// Human-readable banner summary for the local `ReviewPause` HUD ONLY.
    /// Forbidden in telemetry (`FF-3`).
    pub display_summary: String,
}

impl ReviewPromptDescriptor {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if self.review_id.trim().is_empty() {
            return Err(CopilotContractError::new(
                "review_id",
                "review_id must not be empty",
            ));
        }
        if self.review_id.chars().count() > MAX_REVIEW_ID_CHARS {
            return Err(CopilotContractError::new(
                "review_id",
                format!("review_id exceeds {MAX_REVIEW_ID_CHARS} characters"),
            ));
        }
        if self.action_kind.trim().is_empty() {
            return Err(CopilotContractError::new(
                "action_kind",
                "action_kind must not be empty",
            ));
        }
        if self.action_kind.chars().count() > MAX_REVIEW_ID_CHARS {
            return Err(CopilotContractError::new(
                "action_kind",
                format!("action_kind exceeds {MAX_REVIEW_ID_CHARS} characters"),
            ));
        }
        if self.reason_code.trim().is_empty() {
            return Err(CopilotContractError::new(
                "reason_code",
                "reason_code must not be empty",
            ));
        }
        if self.reason_code.chars().count() > MAX_REVIEW_ID_CHARS {
            return Err(CopilotContractError::new(
                "reason_code",
                format!("reason_code exceeds {MAX_REVIEW_ID_CHARS} characters"),
            ));
        }
        if !(MIN_REVIEW_TIMEOUT_MS..=MAX_REVIEW_TIMEOUT_MS).contains(&self.expires_in_ms) {
            return Err(CopilotContractError::new(
                "expires_in_ms",
                format!(
                    "expires_in_ms must be between {MIN_REVIEW_TIMEOUT_MS} and {MAX_REVIEW_TIMEOUT_MS}"
                ),
            ));
        }
        if self.display_summary.trim().is_empty() {
            return Err(CopilotContractError::new(
                "display_summary",
                "display_summary must not be empty",
            ));
        }
        if self.display_summary.chars().count() > MAX_REVIEW_SUMMARY_CHARS {
            return Err(CopilotContractError::new(
                "display_summary",
                format!("display_summary exceeds {MAX_REVIEW_SUMMARY_CHARS} characters"),
            ));
        }
        Ok(())
    }
}

/// Control-plane input resolving a pending `ReviewPause` gate.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ReviewDecisionInput {
    pub review_id: String,
    pub decision: ReviewDecision,
}

impl ReviewDecisionInput {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if self.review_id.trim().is_empty() {
            return Err(CopilotContractError::new(
                "review_id",
                "review_id must not be empty",
            ));
        }
        if self.review_id.chars().count() > MAX_REVIEW_ID_CHARS {
            return Err(CopilotContractError::new(
                "review_id",
                format!("review_id exceeds {MAX_REVIEW_ID_CHARS} characters"),
            ));
        }
        Ok(())
    }
}

const fn default_tier2_schema_version() -> u32 {
    TIER2_MANIFEST_SCHEMA_VERSION
}

const fn default_tier2_intra_threads() -> usize {
    DEFAULT_TIER2_INTRA_THREADS
}

const fn default_tier2_temperature() -> f32 {
    DEFAULT_TIER2_TEMPERATURE
}

const fn default_tier2_low_risk_threshold() -> f32 {
    DEFAULT_TIER2_LOW_RISK_THRESHOLD
}

const fn default_tier2_min_confidence() -> f32 {
    DEFAULT_TIER2_MIN_CONFIDENCE
}

const fn default_tier2_abstention_entropy_threshold() -> f32 {
    DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD
}

const fn default_tier2_max_seq_bytes() -> usize {
    DEFAULT_TIER2_MAX_SEQ_BYTES
}

const fn default_tier2_max_option_bytes() -> usize {
    DEFAULT_TIER2_MAX_OPTION_BYTES
}

fn is_valid_sha256_hex(raw: &str) -> bool {
    raw.len() == 64 && raw.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn validate_manifest_text_field(
    field: &'static str,
    value: &str,
) -> Result<(), CopilotContractError> {
    if value.trim().is_empty() {
        return Err(CopilotContractError::new(
            field,
            format!("{field} must not be empty"),
        ));
    }
    if value.chars().count() > MAX_TIER2_MANIFEST_TEXT_CHARS {
        return Err(CopilotContractError::new(
            field,
            format!("{field} exceeds {MAX_TIER2_MANIFEST_TEXT_CHARS} characters"),
        ));
    }
    if value.chars().any(char::is_control) {
        return Err(CopilotContractError::new(
            field,
            format!("{field} must not contain control characters"),
        ));
    }
    Ok(())
}

fn validate_relative_manifest_path(
    field: &'static str,
    raw: &str,
) -> Result<(), CopilotContractError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed != raw {
        return Err(CopilotContractError::new(
            field,
            format!("{field} must be a non-empty relative path without leading/trailing spaces"),
        ));
    }
    if raw.chars().count() > MAX_TIER2_MANIFEST_PATH_CHARS {
        return Err(CopilotContractError::new(
            field,
            format!("{field} exceeds {MAX_TIER2_MANIFEST_PATH_CHARS} characters"),
        ));
    }
    if raw.chars().any(char::is_control) {
        return Err(CopilotContractError::new(
            field,
            format!("{field} must not contain control characters"),
        ));
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(CopilotContractError::new(
            field,
            format!("{field} must be a relative path, not an absolute path"),
        ));
    }
    if raw.contains(':') {
        return Err(CopilotContractError::new(
            field,
            format!("{field} must not contain a drive prefix or colon"),
        ));
    }
    if raw == "." {
        return Err(CopilotContractError::new(
            field,
            format!("{field} must name a model file, not `.`"),
        ));
    }
    if raw
        .split(['/', '\\'])
        .any(|segment| segment.is_empty() || segment == "..")
    {
        return Err(CopilotContractError::new(
            field,
            format!("{field} must not contain empty segments or `..` path traversal"),
        ));
    }
    Ok(())
}

/// Pinned local manifest and calibration parameters for the optional Phase 2B
/// Tier-2 (`CUA-S1-Nano` ONNX INT8) semantic guardrail (ADR-002).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Tier2ModelManifest {
    #[serde(default = "default_tier2_schema_version")]
    pub schema_version: u32,
    pub model_name: String,
    pub model_version: String,
    pub license: String,
    pub onnx_path: String,
    pub onnx_sha256: String,
    pub runtime_library_version: String,
    pub runtime_library_sha256: String,
    #[serde(default = "default_tier2_intra_threads")]
    pub intra_threads: usize,
    #[serde(default = "default_tier2_temperature")]
    pub temperature: f32,
    #[serde(default = "default_tier2_low_risk_threshold")]
    pub low_risk_threshold: f32,
    #[serde(default = "default_tier2_min_confidence")]
    pub min_confidence: f32,
    #[serde(default = "default_tier2_abstention_entropy_threshold")]
    pub abstention_entropy_threshold: f32,
    #[serde(default = "default_tier2_max_seq_bytes")]
    pub max_seq_bytes: usize,
    #[serde(default = "default_tier2_max_option_bytes")]
    pub max_option_bytes: usize,
}

impl Tier2ModelManifest {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if self.schema_version != TIER2_MANIFEST_SCHEMA_VERSION {
            return Err(CopilotContractError::new(
                "schema_version",
                format!("schema_version must equal {TIER2_MANIFEST_SCHEMA_VERSION}"),
            ));
        }
        validate_manifest_text_field("model_name", &self.model_name)?;
        validate_manifest_text_field("model_version", &self.model_version)?;
        validate_manifest_text_field("license", &self.license)?;
        validate_relative_manifest_path("onnx_path", &self.onnx_path)?;
        if !is_valid_sha256_hex(&self.onnx_sha256) {
            return Err(CopilotContractError::new(
                "onnx_sha256",
                "onnx_sha256 must be exactly 64 hexadecimal characters",
            ));
        }
        validate_manifest_text_field("runtime_library_version", &self.runtime_library_version)?;
        if !is_valid_sha256_hex(&self.runtime_library_sha256) {
            return Err(CopilotContractError::new(
                "runtime_library_sha256",
                "runtime_library_sha256 must be exactly 64 hexadecimal characters",
            ));
        }
        if !(1..=MAX_TIER2_INTRA_THREADS).contains(&self.intra_threads) {
            return Err(CopilotContractError::new(
                "intra_threads",
                format!("intra_threads must be between 1 and {MAX_TIER2_INTRA_THREADS}"),
            ));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(CopilotContractError::new(
                "temperature",
                "temperature must be a finite number strictly greater than 0.0",
            ));
        }
        if !self.low_risk_threshold.is_finite()
            || self.low_risk_threshold <= 0.0
            || self.low_risk_threshold >= 1.0
        {
            return Err(CopilotContractError::new(
                "low_risk_threshold",
                "low_risk_threshold must be a finite number strictly within (0.0, 1.0)",
            ));
        }
        if !self.min_confidence.is_finite()
            || self.min_confidence <= 0.0
            || self.min_confidence > 1.0
        {
            return Err(CopilotContractError::new(
                "min_confidence",
                "min_confidence must be a finite number within (0.0, 1.0]",
            ));
        }
        if !self.abstention_entropy_threshold.is_finite()
            || self.abstention_entropy_threshold <= 0.0
        {
            return Err(CopilotContractError::new(
                "abstention_entropy_threshold",
                "abstention_entropy_threshold must be a finite number strictly greater than 0.0",
            ));
        }
        if !(1..=MAX_TIER2_MAX_SEQ_BYTES).contains(&self.max_seq_bytes) {
            return Err(CopilotContractError::new(
                "max_seq_bytes",
                format!("max_seq_bytes must be between 1 and {MAX_TIER2_MAX_SEQ_BYTES}"),
            ));
        }
        if !(1..=MAX_TIER2_MAX_OPTION_BYTES).contains(&self.max_option_bytes) {
            return Err(CopilotContractError::new(
                "max_option_bytes",
                format!("max_option_bytes must be between 1 and {MAX_TIER2_MAX_OPTION_BYTES}"),
            ));
        }
        Ok(())
    }
}

/// Closed decision vocabulary emitted by the optional Tier-2 guardrail.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Tier2DecisionKind {
    Allow,
    RequireReview,
    AbstainOod,
    Timeout,
    Unavailable,
    Error,
}

/// Calibrated probability score produced by a Tier-2 semantic classifier.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Tier2Score {
    pub risk_score: f32,
    pub confidence: f32,
    pub entropy: f32,
    pub abstained: bool,
    pub latency_us: u64,
}

impl Tier2Score {
    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if !self.risk_score.is_finite() || !(0.0..=1.0).contains(&self.risk_score) {
            return Err(CopilotContractError::new(
                "risk_score",
                "risk_score must be a finite probability in [0.0, 1.0]",
            ));
        }
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(CopilotContractError::new(
                "confidence",
                "confidence must be a finite probability in [0.0, 1.0]",
            ));
        }
        if !self.entropy.is_finite() || self.entropy < 0.0 {
            return Err(CopilotContractError::new(
                "entropy",
                "entropy must be a finite non-negative number",
            ));
        }
        Ok(())
    }
}

fn probability_to_bps(probability: f32) -> Option<u16> {
    if !probability.is_finite() {
        return None;
    }
    let clamped = probability.clamp(0.0, 1.0);
    Some((clamped * 10_000.0).round() as u16)
}

fn risk_score_to_bucket(risk_score: f32) -> Option<u8> {
    if !risk_score.is_finite() {
        return None;
    }
    let clamped = risk_score.clamp(0.0, 1.0);
    Some(((clamped * 10.0).floor() as u8).min(9))
}

/// Zero-PII Tier-2 observation embedded inside wide-event telemetry (FF-3).
///
/// Compile-time zero-PII invariant: `Copy + Eq` with zero `String` fields.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct Tier2ShadowObservation {
    pub mode: Tier2Mode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risk_score_bps: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence_bps: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score_bucket: Option<u8>,
    pub latency_us: u64,
    pub shadow_verdict: Tier2DecisionKind,
    pub ood_abstain: bool,
}

impl Tier2ShadowObservation {
    /// Construct a zero-PII telemetry observation from a calibrated [`Tier2Score`].
    pub fn from_score(
        mode: Tier2Mode,
        shadow_verdict: Tier2DecisionKind,
        score: &Tier2Score,
    ) -> Self {
        Self {
            mode,
            risk_score_bps: probability_to_bps(score.risk_score),
            confidence_bps: probability_to_bps(score.confidence),
            score_bucket: risk_score_to_bucket(score.risk_score),
            latency_us: score.latency_us,
            shadow_verdict,
            ood_abstain: score.abstained || shadow_verdict == Tier2DecisionKind::AbstainOod,
        }
    }

    /// Construct a zero-PII telemetry observation when no score was produced
    /// (for example on timeout, unavailable model, or inference error).
    pub const fn without_score(
        mode: Tier2Mode,
        shadow_verdict: Tier2DecisionKind,
        latency_us: u64,
        ood_abstain: bool,
    ) -> Self {
        Self {
            mode,
            risk_score_bps: None,
            confidence_bps: None,
            score_bucket: None,
            latency_us,
            shadow_verdict,
            ood_abstain,
        }
    }

    pub fn validate(&self) -> Result<(), CopilotContractError> {
        if let Some(bps) = self.risk_score_bps {
            if bps > 10_000 {
                return Err(CopilotContractError::new(
                    "risk_score_bps",
                    "risk_score_bps must be within 0..=10_000",
                ));
            }
        }
        if let Some(bps) = self.confidence_bps {
            if bps > 10_000 {
                return Err(CopilotContractError::new(
                    "confidence_bps",
                    "confidence_bps must be within 0..=10_000",
                ));
            }
        }
        if let Some(bucket) = self.score_bucket {
            if bucket > 9 {
                return Err(CopilotContractError::new(
                    "score_bucket",
                    "score_bucket must be within 0..=9",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{manifest, schema_settings, SetAgentCursorInput};

    fn sample_annotation(id: &str) -> OverlayAnnotationInput {
        OverlayAnnotationInput {
            id: id.to_owned(),
            shape: OverlayShape::Box,
            anchor: OverlayAnchor::ElementToken {
                element_token: "s00000001:4".to_owned(),
            },
            label: Some("Click Submit".to_owned()),
            tone: OverlayTone::Focus,
            ttl_ms: DEFAULT_ANNOTATION_TTL_MS,
        }
    }

    #[test]
    fn overlay_input_and_output_round_trip_and_apply_defaults() {
        let input: OverlayInput = serde_json::from_value(json!({
            "session": "copilot-1",
            "mode": "guide",
            "annotate": [
                {
                    "id": "a1",
                    "shape": "circle",
                    "anchor": { "element_token": "s00000001:7" }
                },
                {
                    "id": "a2",
                    "shape": "arrow",
                    "anchor": { "rect": [10.0, 20.0, 120.0, 44.0] },
                    "label": "Save button",
                    "tone": "warning",
                    "ttl_ms": 2500
                }
            ],
            "hud_text": {
                "text": "Reviewing changes before submit"
            }
        }))
        .unwrap();
        assert!(input.validate().is_ok());
        assert_eq!(input.mode, Some(OverlayMode::Guide));
        assert!(!input.clear);
        let annotations = input.annotate.as_ref().unwrap();
        assert_eq!(annotations[0].tone, OverlayTone::Info);
        assert_eq!(annotations[0].ttl_ms, DEFAULT_ANNOTATION_TTL_MS);
        let hud = input.hud_text.as_ref().unwrap();
        assert_eq!(hud.placement, OverlayHudPlacement::TopCenter);
        assert_eq!(hud.ttl_ms, DEFAULT_HUD_TTL_MS);

        let serialized = serde_json::to_value(&input).unwrap();
        assert_eq!(
            serialized["annotate"][0]["anchor"],
            json!({ "element_token": "s00000001:7" })
        );
        assert_eq!(
            serialized["annotate"][1]["anchor"],
            json!({ "rect": [10.0, 20.0, 120.0, 44.0] })
        );
        let reparsed: OverlayInput = serde_json::from_value(serialized).unwrap();
        assert_eq!(reparsed, input);

        let output = OverlayOutput {
            mode: OverlayMode::Guide,
            active_annotations: 2,
            hud_active: true,
            capture_exclusion_supported: true,
        };
        let encoded_output = serde_json::to_value(&output).unwrap();
        assert_eq!(
            serde_json::from_value::<OverlayOutput>(encoded_output).unwrap(),
            output
        );
    }

    #[test]
    fn overlay_anchor_and_structs_reject_ambiguous_or_unknown_fields() {
        assert!(serde_json::from_value::<OverlayAnchor>(json!({
            "element_token": "s00000001:1",
            "rect": [0.0, 0.0, 10.0, 10.0]
        }))
        .is_err());
        assert!(serde_json::from_value::<OverlayAnchor>(json!({})).is_err());
        assert!(serde_json::from_value::<OverlayAnchor>(json!({
            "element_token": "s00000001:1",
            "unexpected": true
        }))
        .is_err());
        assert!(serde_json::from_value::<OverlayInput>(json!({
            "mode": "act",
            "unknown_flag": 1
        }))
        .is_err());
        assert!(serde_json::from_value::<OverlayHudTextInput>(json!({
            "text": "hello",
            "extra": "nope"
        }))
        .is_err());
    }

    #[test]
    fn overlay_validation_enforces_all_bounds() {
        // Exactly 16 annotations pass; 17 fail.
        let mut sixteen = OverlayInput {
            annotate: Some(
                (0..MAX_OVERLAY_ANNOTATIONS)
                    .map(|i| sample_annotation(&format!("id-{i}")))
                    .collect(),
            ),
            ..OverlayInput::default()
        };
        assert!(sixteen.validate().is_ok());
        sixteen
            .annotate
            .as_mut()
            .unwrap()
            .push(sample_annotation("id-16"));
        assert_eq!(sixteen.validate().unwrap_err().field, "annotate");

        // Empty, duplicate, and oversized ids fail.
        let empty_id = OverlayInput {
            annotate: Some(vec![sample_annotation("   ")]),
            ..OverlayInput::default()
        };
        assert_eq!(empty_id.validate().unwrap_err().field, "annotate.id");

        let dup_id = OverlayInput {
            annotate: Some(vec![sample_annotation("dup"), sample_annotation("dup")]),
            ..OverlayInput::default()
        };
        assert_eq!(dup_id.validate().unwrap_err().field, "annotate.id");

        let exact_id = OverlayInput {
            annotate: Some(vec![sample_annotation(
                &"a".repeat(MAX_OVERLAY_ANNOTATION_ID_CHARS),
            )]),
            ..OverlayInput::default()
        };
        assert!(exact_id.validate().is_ok());
        let long_id = OverlayInput {
            annotate: Some(vec![sample_annotation(
                &"a".repeat(MAX_OVERLAY_ANNOTATION_ID_CHARS + 1),
            )]),
            ..OverlayInput::default()
        };
        assert_eq!(long_id.validate().unwrap_err().field, "annotate.id");

        // Label length boundary: 120 passes, 121 fails.
        let mut ann = sample_annotation("lbl");
        ann.label = Some("x".repeat(MAX_OVERLAY_LABEL_CHARS));
        assert!(ann.validate().is_ok());
        ann.label = Some("x".repeat(MAX_OVERLAY_LABEL_CHARS + 1));
        assert_eq!(ann.validate().unwrap_err().field, "annotate.label");

        // Annotation TTL bounds: 250..=30_000 pass; 249 and 30_001 fail.
        let mut ann = sample_annotation("ttl");
        for ok in [MIN_ANNOTATION_TTL_MS, MAX_ANNOTATION_TTL_MS] {
            ann.ttl_ms = ok;
            assert!(ann.validate().is_ok());
        }
        for bad in [MIN_ANNOTATION_TTL_MS - 1, MAX_ANNOTATION_TTL_MS + 1] {
            ann.ttl_ms = bad;
            assert_eq!(ann.validate().unwrap_err().field, "annotate.ttl_ms");
        }

        // HUD text length and TTL bounds.
        let mut hud = OverlayHudTextInput {
            text: "h".repeat(MAX_OVERLAY_HUD_TEXT_CHARS),
            placement: OverlayHudPlacement::BottomCenter,
            ttl_ms: MIN_HUD_TTL_MS,
        };
        assert!(hud.validate().is_ok());
        hud.ttl_ms = MAX_HUD_TTL_MS;
        assert!(hud.validate().is_ok());
        hud.ttl_ms = MIN_HUD_TTL_MS - 1;
        assert_eq!(hud.validate().unwrap_err().field, "hud_text.ttl_ms");
        hud.ttl_ms = MAX_HUD_TTL_MS + 1;
        assert_eq!(hud.validate().unwrap_err().field, "hud_text.ttl_ms");
        hud.ttl_ms = DEFAULT_HUD_TTL_MS;
        hud.text = "   ".to_owned();
        assert_eq!(hud.validate().unwrap_err().field, "hud_text.text");
        hud.text = "h".repeat(MAX_OVERLAY_HUD_TEXT_CHARS + 1);
        assert_eq!(hud.validate().unwrap_err().field, "hud_text.text");

        // Anchor rect non-finite and non-positive dimensions fail.
        for bad_rect in [
            [f64::NAN, 0.0, 10.0, 10.0],
            [0.0, f64::INFINITY, 10.0, 10.0],
            [0.0, 0.0, 0.0, 10.0],
            [0.0, 0.0, -5.0, 10.0],
            [0.0, 0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0, -1.0],
        ] {
            let mut bad_ann = sample_annotation("rect");
            bad_ann.anchor = OverlayAnchor::Rect { rect: bad_rect };
            assert_eq!(
                bad_ann.validate().unwrap_err().field,
                "annotate.anchor.rect"
            );
        }
        let mut empty_token = sample_annotation("tok");
        empty_token.anchor = OverlayAnchor::ElementToken {
            element_token: "  ".to_owned(),
        };
        assert_eq!(
            empty_token.validate().unwrap_err().field,
            "annotate.anchor.element_token"
        );
    }

    #[test]
    fn actuation_profile_and_takeover_contracts_round_trip_and_enforce_adr_003() {
        assert_eq!(ActuationProfile::default(), ActuationProfile::Balanced);
        for (raw, expected) in [
            ("\"slow\"", ActuationProfile::Slow),
            ("\"balanced\"", ActuationProfile::Balanced),
            ("\"fast\"", ActuationProfile::Fast),
        ] {
            let parsed: ActuationProfile = serde_json::from_str(raw).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(serde_json::to_string(&parsed).unwrap(), raw);
        }

        let cfg = UserTakeoverConfig::default();
        assert!(cfg.auto_yield);
        assert_eq!(cfg.mouse_threshold_px, DEFAULT_MOUSE_THRESHOLD_PX);
        assert!(cfg.hud_exempt_during_review);
        assert_eq!(cfg.kill_switch.windows, DEFAULT_KILL_SWITCH_WINDOWS);
        assert_eq!(cfg.kill_switch.macos, DEFAULT_KILL_SWITCH_MACOS);
        assert_eq!(cfg.kill_switch.linux, DEFAULT_KILL_SWITCH_LINUX);
        assert!(cfg.kill_switch.remappable);
        assert!(cfg.validate().is_ok());

        let reparsed: UserTakeoverConfig =
            serde_json::from_value(serde_json::to_value(&cfg).unwrap()).unwrap();
        assert_eq!(reparsed, cfg);

        // ADR-003 forbids Ctrl+Shift+Esc on Windows regardless of casing, spacing, or order.
        for forbidden in [
            "ctrl+shift+esc",
            "Ctrl+Shift+Esc",
            " ctrl + shift + esc ",
            "Shift+Ctrl+Esc",
        ] {
            let mut bad = UserTakeoverConfig::default();
            bad.kill_switch.windows = forbidden.to_owned();
            assert_eq!(
                bad.validate().unwrap_err().field,
                "kill_switch.windows",
                "expected `{forbidden}` to be rejected"
            );
        }
        // Alternative Windows shortcut is accepted.
        let mut alt = UserTakeoverConfig::default();
        alt.kill_switch.windows = "ctrl+shift+backspace".to_owned();
        assert!(alt.validate().is_ok());

        // Empty or malformed hotkeys and out-of-range thresholds fail.
        for bad_px in [0, MAX_MOUSE_THRESHOLD_PX + 1] {
            let bad = UserTakeoverConfig {
                mouse_threshold_px: bad_px,
                ..UserTakeoverConfig::default()
            };
            assert_eq!(bad.validate().unwrap_err().field, "mouse_threshold_px");
        }
        let mut blank_mac = UserTakeoverConfig::default();
        blank_mac.kill_switch.macos = "   ".to_owned();
        assert_eq!(blank_mac.validate().unwrap_err().field, "kill_switch.macos");

        let interrupt = UserTakeoverInterrupt {
            reason: TakeoverReason::ExternalTakeover,
            trigger: TakeoverTrigger::PointerButton,
            target_epoch: 42,
            session_state: SessionArbitrationState::PausedByUser,
            monotonic_us: 982_341_200,
            unattempted_actions: 3,
        };
        let encoded = serde_json::to_value(&interrupt).unwrap();
        assert_eq!(encoded["reason"], json!("external_takeover"));
        assert_eq!(encoded["trigger"], json!("pointer_button"));
        assert_eq!(encoded["session_state"], json!("paused_by_user"));
        assert_eq!(
            serde_json::from_value::<UserTakeoverInterrupt>(encoded).unwrap(),
            interrupt
        );
    }

    #[test]
    fn overlay_tool_schema_and_derived_schemas_match_contract() {
        let schema = overlay_tool_schema();
        assert_eq!(schema["type"], json!("object"));
        assert_eq!(schema["additionalProperties"], json!(false));
        assert_eq!(
            schema["properties"]["mode"]["enum"],
            json!(["act", "guide"])
        );
        assert_eq!(
            schema["properties"]["annotate"]["maxItems"],
            json!(MAX_OVERLAY_ANNOTATIONS)
        );
        assert_eq!(
            schema["properties"]["annotate"]["items"]["properties"]["anchor"]["oneOf"]
                .as_array()
                .map(Vec::len),
            Some(2)
        );
        assert_eq!(
            schema["properties"]["hud_text"]["properties"]["text"]["maxLength"],
            json!(MAX_OVERLAY_HUD_TEXT_CHARS)
        );
        assert_eq!(schema["properties"]["clear"]["type"], json!("boolean"));

        // Verify schemars 1.2.1 root schema generation succeeds for all public types.
        assert!(serde_json::to_value(
            schema_settings()
                .into_generator()
                .into_root_schema_for::<OverlayInput>()
        )
        .is_ok());
        assert!(serde_json::to_value(
            schema_settings()
                .into_generator()
                .into_root_schema_for::<UserTakeoverConfig>()
        )
        .is_ok());
        assert!(serde_json::to_value(
            schema_settings()
                .into_generator()
                .into_root_schema_for::<UserTakeoverInterrupt>()
        )
        .is_ok());
    }

    #[test]
    fn ff2_manifest_excludes_overlay_and_cursor_still_refuses_retired_fields() {
        assert!(
            !manifest().tools.iter().any(|tool| tool.name == "overlay"),
            "overlay must stay gated on the copilot packed surface, not the legacy manifest"
        );
        for retired in ["theme", "motion"] {
            let err = serde_json::from_value::<SetAgentCursorInput>(json!({
                "session": "s",
                "enabled": true,
                retired: {}
            }))
            .unwrap_err();
            assert!(err.to_string().contains(retired), "{err}");
        }
    }

    #[test]
    fn action_risk_policy_config_defaults_round_trip_and_validate_bounds() {
        let cfg = ActionRiskPolicyConfig::default();
        assert!(cfg.enabled);
        assert_eq!(cfg.tier2_mode, Tier2Mode::Off);
        assert_eq!(cfg.tier2_timeout_ms, DEFAULT_TIER2_TIMEOUT_MS);
        assert_eq!(cfg.review_timeout_ms, DEFAULT_REVIEW_TIMEOUT_MS);
        assert_eq!(cfg.fail_mode, FailMode::ClosedToReview);
        assert_eq!(
            cfg.irreversible_label_patterns.len(),
            DEFAULT_IRREVERSIBLE_LABEL_PATTERNS.len()
        );
        assert!(cfg
            .sensitive_process_rules
            .iter()
            .any(|rule| rule.name_pattern == "powershell"));
        assert!(cfg
            .sensitive_process_rules
            .iter()
            .any(|rule| rule.name_pattern == "1password"));
        assert!(cfg
            .sensitive_process_rules
            .iter()
            .any(|rule| rule.name_pattern == "console.aws"));
        assert!(cfg.validate().is_ok());

        // Empty JSON object deserializes to full safe defaults.
        let from_empty: ActionRiskPolicyConfig = serde_json::from_value(json!({})).unwrap();
        assert_eq!(from_empty, cfg);

        // Full round-trip.
        let reparsed: ActionRiskPolicyConfig =
            serde_json::from_value(serde_json::to_value(&cfg).unwrap()).unwrap();
        assert_eq!(reparsed, cfg);

        // Unknown fields rejected.
        assert!(serde_json::from_value::<ActionRiskPolicyConfig>(json!({
            "unknown_policy_field": true
        }))
        .is_err());

        // Timeout bounds.
        for bad_t2 in [0, MAX_TIER2_TIMEOUT_MS + 1] {
            let bad = ActionRiskPolicyConfig {
                tier2_timeout_ms: bad_t2,
                ..ActionRiskPolicyConfig::default()
            };
            assert_eq!(bad.validate().unwrap_err().field, "tier2_timeout_ms");
        }
        for bad_review in [MIN_REVIEW_TIMEOUT_MS - 1, MAX_REVIEW_TIMEOUT_MS + 1] {
            let bad = ActionRiskPolicyConfig {
                review_timeout_ms: bad_review,
                ..ActionRiskPolicyConfig::default()
            };
            assert_eq!(bad.validate().unwrap_err().field, "review_timeout_ms");
        }

        // Fail-closed: empty irreversible patterns rejected when enabled == true,
        // allowed only when explicitly disabled.
        let empty_enabled = ActionRiskPolicyConfig {
            enabled: true,
            irreversible_label_patterns: Vec::new(),
            ..ActionRiskPolicyConfig::default()
        };
        assert_eq!(
            empty_enabled.validate().unwrap_err().field,
            "irreversible_label_patterns"
        );
        let empty_disabled = ActionRiskPolicyConfig {
            enabled: false,
            irreversible_label_patterns: Vec::new(),
            ..ActionRiskPolicyConfig::default()
        };
        assert!(empty_disabled.validate().is_ok());

        // Pattern count, blank, and oversized length bounds.
        let too_many_labels = ActionRiskPolicyConfig {
            irreversible_label_patterns: (0..=MAX_POLICY_PATTERNS)
                .map(|i| format!("pat-{i}"))
                .collect(),
            ..ActionRiskPolicyConfig::default()
        };
        assert_eq!(
            too_many_labels.validate().unwrap_err().field,
            "irreversible_label_patterns"
        );
        let blank_label = ActionRiskPolicyConfig {
            irreversible_label_patterns: vec!["   ".to_owned()],
            ..ActionRiskPolicyConfig::default()
        };
        assert_eq!(
            blank_label.validate().unwrap_err().field,
            "irreversible_label_patterns"
        );
        let long_label = ActionRiskPolicyConfig {
            irreversible_label_patterns: vec!["a".repeat(MAX_POLICY_PATTERN_CHARS + 1)],
            ..ActionRiskPolicyConfig::default()
        };
        assert_eq!(
            long_label.validate().unwrap_err().field,
            "irreversible_label_patterns"
        );

        let too_many_rules = ActionRiskPolicyConfig {
            sensitive_process_rules: (0..=MAX_POLICY_PATTERNS)
                .map(|i| SensitiveProcessRule {
                    name_pattern: format!("proc-{i}"),
                    role_filter: None,
                    force_tier: None,
                })
                .collect(),
            ..ActionRiskPolicyConfig::default()
        };
        assert_eq!(
            too_many_rules.validate().unwrap_err().field,
            "sensitive_process_rules"
        );
        let blank_rule = ActionRiskPolicyConfig {
            sensitive_process_rules: vec![SensitiveProcessRule {
                name_pattern: "  ".to_owned(),
                role_filter: None,
                force_tier: None,
            }],
            ..ActionRiskPolicyConfig::default()
        };
        assert_eq!(
            blank_rule.validate().unwrap_err().field,
            "sensitive_process_rules.name_pattern"
        );
    }

    #[test]
    fn review_prompt_and_decision_contracts_validate_and_generate_schemas() {
        let prompt = ReviewPromptDescriptor {
            review_id: "rev-0001".to_owned(),
            action_kind: "click".to_owned(),
            risk_tier: GuardRiskTier::IrreversibleWrite,
            reason_code: "irreversible_label".to_owned(),
            expires_in_ms: DEFAULT_REVIEW_TIMEOUT_MS,
            display_summary: "Confirm click on Send button".to_owned(),
        };
        assert!(prompt.validate().is_ok());
        let encoded_prompt = serde_json::to_value(&prompt).unwrap();
        assert_eq!(encoded_prompt["risk_tier"], json!("irreversible_write"));
        assert_eq!(
            serde_json::from_value::<ReviewPromptDescriptor>(encoded_prompt).unwrap(),
            prompt
        );

        let bad_review_id = ReviewPromptDescriptor {
            review_id: "r".repeat(MAX_REVIEW_ID_CHARS + 1),
            ..prompt.clone()
        };
        assert_eq!(bad_review_id.validate().unwrap_err().field, "review_id");

        let bad_summary = ReviewPromptDescriptor {
            display_summary: "s".repeat(MAX_REVIEW_SUMMARY_CHARS + 1),
            ..prompt.clone()
        };
        assert_eq!(bad_summary.validate().unwrap_err().field, "display_summary");

        let bad_expiry = ReviewPromptDescriptor {
            expires_in_ms: 0,
            ..prompt
        };
        assert_eq!(bad_expiry.validate().unwrap_err().field, "expires_in_ms");

        let decision = ReviewDecisionInput {
            review_id: "rev-0001".to_owned(),
            decision: ReviewDecision::Confirm,
        };
        assert!(decision.validate().is_ok());
        let encoded_decision = serde_json::to_value(&decision).unwrap();
        assert_eq!(encoded_decision["decision"], json!("confirm"));
        assert_eq!(
            serde_json::from_value::<ReviewDecisionInput>(encoded_decision).unwrap(),
            decision
        );

        assert!(serde_json::from_value::<ReviewDecisionInput>(json!({
            "review_id": "rev-0001",
            "decision": "reject",
            "unexpected": 1
        }))
        .is_err());
        let empty_decision_id = ReviewDecisionInput {
            review_id: "  ".to_owned(),
            decision: ReviewDecision::Reject,
        };
        assert_eq!(
            empty_decision_id.validate().unwrap_err().field,
            "review_id"
        );

        // schemars 1.2.1 root schema generation succeeds for all new guardrail types.
        assert!(serde_json::to_value(
            schema_settings()
                .into_generator()
                .into_root_schema_for::<ActionRiskPolicyConfig>()
        )
        .is_ok());
        assert!(serde_json::to_value(
            schema_settings()
                .into_generator()
                .into_root_schema_for::<ReviewPromptDescriptor>()
        )
        .is_ok());
        assert!(serde_json::to_value(
            schema_settings()
                .into_generator()
                .into_root_schema_for::<ReviewDecisionInput>()
        )
        .is_ok());
    }

    fn sample_tier2_manifest() -> Tier2ModelManifest {
        Tier2ModelManifest {
            schema_version: TIER2_MANIFEST_SCHEMA_VERSION,
            model_name: "cua-s1-nano-guard".to_owned(),
            model_version: "0.1.0-int8".to_owned(),
            license: "Apache-2.0".to_owned(),
            onnx_path: "models/cua_s1_nano_int8.onnx".to_owned(),
            onnx_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                .to_owned(),
            runtime_library_version: "1.22.0".to_owned(),
            runtime_library_sha256:
                "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".to_owned(),
            intra_threads: DEFAULT_TIER2_INTRA_THREADS,
            temperature: DEFAULT_TIER2_TEMPERATURE,
            low_risk_threshold: DEFAULT_TIER2_LOW_RISK_THRESHOLD,
            min_confidence: DEFAULT_TIER2_MIN_CONFIDENCE,
            abstention_entropy_threshold: DEFAULT_TIER2_ABSTENTION_ENTROPY_THRESHOLD,
            max_seq_bytes: DEFAULT_TIER2_MAX_SEQ_BYTES,
            max_option_bytes: DEFAULT_TIER2_MAX_OPTION_BYTES,
        }
    }

    #[test]
    fn tier2_manifest_score_and_observation_round_trip_defaults_and_schemas() {
        let minimal: Tier2ModelManifest = serde_json::from_value(json!({
            "model_name": "cua-s1-nano-guard",
            "model_version": "0.1.0-int8",
            "license": "Apache-2.0",
            "onnx_path": "models/cua_s1_nano_int8.onnx",
            "onnx_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "runtime_library_version": "1.22.0",
            "runtime_library_sha256": "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
        }))
        .unwrap();
        assert_eq!(minimal, sample_tier2_manifest());
        assert!(minimal.validate().is_ok());

        let roundtripped: Tier2ModelManifest =
            serde_json::from_value(serde_json::to_value(&minimal).unwrap()).unwrap();
        assert_eq!(roundtripped, minimal);

        let score = Tier2Score {
            risk_score: 0.145,
            confidence: 0.855,
            entropy: 0.41,
            abstained: false,
            latency_us: 6_250,
        };
        assert!(score.validate().is_ok());
        let reparsed_score: Tier2Score =
            serde_json::from_value(serde_json::to_value(score).unwrap()).unwrap();
        assert_eq!(reparsed_score, score);

        let obs = Tier2ShadowObservation::from_score(
            Tier2Mode::Shadow,
            Tier2DecisionKind::Allow,
            &score,
        );
        assert_eq!(obs.mode, Tier2Mode::Shadow);
        assert_eq!(obs.risk_score_bps, Some(1_450));
        assert_eq!(obs.confidence_bps, Some(8_550));
        assert_eq!(obs.score_bucket, Some(1));
        assert_eq!(obs.latency_us, 6_250);
        assert_eq!(obs.shadow_verdict, Tier2DecisionKind::Allow);
        assert!(!obs.ood_abstain);
        assert!(obs.validate().is_ok());
        let encoded_obs = serde_json::to_value(obs).unwrap();
        assert_eq!(encoded_obs["shadow_verdict"], json!("allow"));
        assert_eq!(
            serde_json::from_value::<Tier2ShadowObservation>(encoded_obs).unwrap(),
            obs
        );

        let edge_one = Tier2Score {
            risk_score: 1.0,
            confidence: 1.0,
            entropy: 0.0,
            abstained: false,
            latency_us: 100,
        };
        let obs_one = Tier2ShadowObservation::from_score(
            Tier2Mode::Enforce,
            Tier2DecisionKind::RequireReview,
            &edge_one,
        );
        assert_eq!(obs_one.risk_score_bps, Some(10_000));
        assert_eq!(obs_one.score_bucket, Some(9));

        let no_score = Tier2ShadowObservation::without_score(
            Tier2Mode::Enforce,
            Tier2DecisionKind::Timeout,
            20_400,
            false,
        );
        let encoded_no_score = serde_json::to_value(no_score).unwrap();
        assert!(encoded_no_score.get("risk_score_bps").is_none());
        assert!(encoded_no_score.get("confidence_bps").is_none());
        assert!(encoded_no_score.get("score_bucket").is_none());
        assert_eq!(encoded_no_score["shadow_verdict"], json!("timeout"));
        assert_eq!(
            serde_json::from_value::<Tier2ShadowObservation>(encoded_no_score).unwrap(),
            no_score
        );

        // schemars 1.2.1 root schema generation succeeds for all Phase 2B Tier-2 types.
        assert!(serde_json::to_value(
            schema_settings()
                .into_generator()
                .into_root_schema_for::<Tier2ModelManifest>()
        )
        .is_ok());
        assert!(serde_json::to_value(
            schema_settings()
                .into_generator()
                .into_root_schema_for::<Tier2Score>()
        )
        .is_ok());
        assert!(serde_json::to_value(
            schema_settings()
                .into_generator()
                .into_root_schema_for::<Tier2ShadowObservation>()
        )
        .is_ok());
    }

    #[test]
    fn tier2_manifest_and_score_validation_rejects_invalid_bounds_paths_hashes_and_unknown_fields()
    {
        let valid = sample_tier2_manifest();

        // Unknown fields rejected across all Tier-2 wire structs.
        assert!(serde_json::from_value::<Tier2ModelManifest>(json!({
            "model_name": "cua-s1-nano-guard",
            "model_version": "0.1.0-int8",
            "license": "Apache-2.0",
            "onnx_path": "model.onnx",
            "onnx_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "runtime_library_version": "1.22.0",
            "runtime_library_sha256": "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
            "unexpected": true
        }))
        .is_err());
        assert!(serde_json::from_value::<Tier2Score>(json!({
            "risk_score": 0.1,
            "confidence": 0.9,
            "entropy": 0.2,
            "abstained": false,
            "latency_us": 100,
            "extra": 1
        }))
        .is_err());
        assert!(serde_json::from_value::<Tier2ShadowObservation>(json!({
            "mode": "shadow",
            "latency_us": 100,
            "shadow_verdict": "allow",
            "ood_abstain": false,
            "label": "must-not-exist"
        }))
        .is_err());

        // schema_version != 1
        let bad_schema = Tier2ModelManifest {
            schema_version: 2,
            ..valid.clone()
        };
        assert_eq!(bad_schema.validate().unwrap_err().field, "schema_version");

        // temperature <= 0 / NaN / inf
        for bad_temp in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let bad = Tier2ModelManifest {
                temperature: bad_temp,
                ..valid.clone()
            };
            assert_eq!(bad.validate().unwrap_err().field, "temperature");
        }

        // low_risk_threshold outside (0, 1)
        for bad_thr in [0.0, 1.0, -0.1, 1.2, f32::NAN] {
            let bad = Tier2ModelManifest {
                low_risk_threshold: bad_thr,
                ..valid.clone()
            };
            assert_eq!(bad.validate().unwrap_err().field, "low_risk_threshold");
        }

        // min_confidence outside (0, 1]
        for bad_conf in [0.0, -0.2, 1.01, f32::NAN] {
            let bad = Tier2ModelManifest {
                min_confidence: bad_conf,
                ..valid.clone()
            };
            assert_eq!(bad.validate().unwrap_err().field, "min_confidence");
        }
        let exact_one_conf = Tier2ModelManifest {
            min_confidence: 1.0,
            ..valid.clone()
        };
        assert!(exact_one_conf.validate().is_ok());

        // abstention_entropy_threshold <= 0 / NaN
        for bad_ent in [0.0, -0.5, f32::NAN, f32::INFINITY] {
            let bad = Tier2ModelManifest {
                abstention_entropy_threshold: bad_ent,
                ..valid.clone()
            };
            assert_eq!(
                bad.validate().unwrap_err().field,
                "abstention_entropy_threshold"
            );
        }

        // Unsafe onnx_path variants
        for bad_path in [
            "",
            "   ",
            ".",
            "../evil.onnx",
            "models/../../evil.onnx",
            "/abs.onnx",
            "\\abs.onnx",
            "C:\\abs.onnx",
            "C:rel.onnx",
            "models//double.onnx",
            "models/evil.onnx/",
        ] {
            let bad = Tier2ModelManifest {
                onnx_path: bad_path.to_owned(),
                ..valid.clone()
            };
            assert_eq!(
                bad.validate().unwrap_err().field,
                "onnx_path",
                "expected `{bad_path}` to be rejected"
            );
        }

        // Invalid SHA-256 hex strings
        for bad_hash in [
            "abc",
            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0",
        ] {
            let bad_onnx = Tier2ModelManifest {
                onnx_sha256: bad_hash.to_owned(),
                ..valid.clone()
            };
            assert_eq!(bad_onnx.validate().unwrap_err().field, "onnx_sha256");

            let bad_rt = Tier2ModelManifest {
                runtime_library_sha256: bad_hash.to_owned(),
                ..valid.clone()
            };
            assert_eq!(
                bad_rt.validate().unwrap_err().field,
                "runtime_library_sha256"
            );
        }

        // intra_threads & byte length bounds
        for bad_threads in [0, MAX_TIER2_INTRA_THREADS + 1] {
            let bad = Tier2ModelManifest {
                intra_threads: bad_threads,
                ..valid.clone()
            };
            assert_eq!(bad.validate().unwrap_err().field, "intra_threads");
        }
        for bad_seq in [0, MAX_TIER2_MAX_SEQ_BYTES + 1] {
            let bad = Tier2ModelManifest {
                max_seq_bytes: bad_seq,
                ..valid.clone()
            };
            assert_eq!(bad.validate().unwrap_err().field, "max_seq_bytes");
        }
        for bad_opt in [0, MAX_TIER2_MAX_OPTION_BYTES + 1] {
            let bad = Tier2ModelManifest {
                max_option_bytes: bad_opt,
                ..valid.clone()
            };
            assert_eq!(bad.validate().unwrap_err().field, "max_option_bytes");
        }

        // Tier2Score validation
        for bad_score in [
            Tier2Score {
                risk_score: -0.01,
                confidence: 0.9,
                entropy: 0.1,
                abstained: false,
                latency_us: 10,
            },
            Tier2Score {
                risk_score: 1.01,
                confidence: 0.9,
                entropy: 0.1,
                abstained: false,
                latency_us: 10,
            },
            Tier2Score {
                risk_score: f32::NAN,
                confidence: 0.9,
                entropy: 0.1,
                abstained: false,
                latency_us: 10,
            },
        ] {
            assert_eq!(bad_score.validate().unwrap_err().field, "risk_score");
        }
        assert_eq!(
            Tier2Score {
                risk_score: 0.2,
                confidence: 1.5,
                entropy: 0.1,
                abstained: false,
                latency_us: 10,
            }
            .validate()
            .unwrap_err()
            .field,
            "confidence"
        );
        assert_eq!(
            Tier2Score {
                risk_score: 0.2,
                confidence: 0.8,
                entropy: -0.01,
                abstained: false,
                latency_us: 10,
            }
            .validate()
            .unwrap_err()
            .field,
            "entropy"
        );
    }
}
