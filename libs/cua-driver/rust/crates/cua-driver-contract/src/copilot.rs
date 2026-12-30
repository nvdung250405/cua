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
}
