// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! `--profile copilot` visual overlay tool handler (`overlay`).
//!
//! Validates [`OverlayInput`], resolves `element_token` anchors against the
//! active view snapshot without leaking app text or user-supplied labels into
//! telemetry, updates [`cursor_overlay::OverlayHost`], and returns a typed
//! [`OverlayOutput`].

use cua_driver_contract::{
    overlay_tool_schema, CopilotContractError, OverlayAnchor, OverlayInput, OverlayMode,
    OverlayOutput,
};
use cua_driver_core::live_telemetry::OverlayExclusionStatus;
use cursor_overlay::{AnchorResolution, OverlayHost, ResolvedAnnotation, ResolvedHudText};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Duration;

/// Structured warning code emitted when an `element_token` cannot be resolved
/// in the current snapshot.
pub const ANCHOR_STALE_WARNING: &str = "anchor_stale";

/// MCP tool descriptor for `overlay` (advertised ONLY when `copilot == true`).
pub fn tool() -> Value {
    json!({
        "name": "overlay",
        "description": concat!(
            "Render click-through visual annotations or a floating HUD message, ",
            "or switch between `act` and `guide` mode. In `guide` mode all OS input ",
            "actions on `computer` are hard-locked while observation and overlays stay active."
        ),
        "inputSchema": overlay_tool_schema(),
    })
}

/// Scope an overlay session key to this MCP connection so concurrent sessions
/// cannot overwrite or clear each other's annotations.
pub fn session_key(connection_scope: &str, requested: Option<&str>) -> String {
    match requested.map(str::trim).filter(|s| !s.is_empty()) {
        Some(label) => {
            let clean: String = label
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
                .take(48)
                .collect();
            if clean.is_empty() {
                format!("overlay-{connection_scope}")
            } else {
                format!("overlay-{clean}-{connection_scope}")
            }
        }
        None => format!("overlay-{connection_scope}"),
    }
}

fn is_valid_rect(rect: [f64; 4]) -> bool {
    let [x, y, w, h] = rect;
    x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0
}

/// Resolve an [`OverlayAnchor`] against the active view's `element_token -> rect`
/// map. Missing tokens or degenerate bounds yield [`AnchorResolution::Stale`].
pub fn resolve_anchor(
    anchor: &OverlayAnchor,
    element_frames: &BTreeMap<String, [f64; 4]>,
) -> AnchorResolution {
    match anchor {
        OverlayAnchor::Rect { rect } => {
            if is_valid_rect(*rect) {
                AnchorResolution::Resolved(*rect)
            } else {
                AnchorResolution::Stale
            }
        }
        OverlayAnchor::ElementToken { element_token } => element_frames
            .get(element_token)
            .copied()
            .filter(|rect| is_valid_rect(*rect))
            .map_or(AnchorResolution::Stale, AnchorResolution::Resolved),
    }
}

/// Whether capture exclusion is supported for the active overlay host on this OS.
pub fn capture_exclusion_supported(host: &OverlayHost) -> bool {
    if !host.excluded_window_ids().is_empty() {
        return true;
    }
    host.configured() && super::os::supports_overlay_capture_exclusion()
}

/// Zero-PII exclusion status inferred directly from the overlay host state.
pub fn current_exclusion_status(host: &OverlayHost) -> OverlayExclusionStatus {
    if !host.may_show_pixels() {
        OverlayExclusionStatus::NotPresent
    } else if !host.excluded_window_ids().is_empty()
        || super::os::supports_overlay_capture_exclusion()
    {
        OverlayExclusionStatus::Clean
    } else {
        OverlayExclusionStatus::NotExcluded
    }
}

/// Map `agent_overlay_capture.status` from a `get_window_state` payload into
/// [`OverlayExclusionStatus`], falling back to the live overlay host state.
pub fn exclusion_status_from_capture(data: &Value, host: &OverlayHost) -> OverlayExclusionStatus {
    match data["agent_overlay_capture"]["status"].as_str() {
        Some("excluded") => OverlayExclusionStatus::Clean,
        Some("not_present") => OverlayExclusionStatus::NotPresent,
        Some("not_excluded") => OverlayExclusionStatus::NotExcluded,
        _ => current_exclusion_status(host),
    }
}

/// Zero-PII result returned by [`apply`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayOutcome {
    pub session_key: String,
    pub output: OverlayOutput,
    pub stale_anchors: usize,
    pub warnings: Vec<&'static str>,
}

impl OverlayOutcome {
    /// Serialize the MCP text payload for the `overlay` tool without echoing
    /// any caller-supplied `hud_text` or annotation `label`.
    pub fn to_json_value(&self) -> Value {
        let mut value = serde_json::to_value(&self.output).expect("OverlayOutput serializes");
        if !self.warnings.is_empty() {
            if let Some(obj) = value.as_object_mut() {
                obj.insert("warnings".into(), json!(self.warnings));
                obj.insert("stale_anchors".into(), json!(self.stale_anchors));
            }
        }
        value
    }
}

/// Validate and apply one `overlay` tool call against `host`.
pub fn apply(
    host: &OverlayHost,
    connection_scope: &str,
    mode: &mut OverlayMode,
    pin_window: Option<u64>,
    element_frames: &BTreeMap<String, [f64; 4]>,
    input: OverlayInput,
) -> Result<OverlayOutcome, CopilotContractError> {
    input.validate()?;
    let key = session_key(connection_scope, input.session.as_deref());

    if input.clear {
        host.clear_annotations(&key);
    }
    if let Some(next_mode) = input.mode {
        *mode = next_mode;
    }

    let mut stale_anchors = 0usize;
    let mut first_target_rect = None;

    if let Some(items) = input.annotate {
        let mut resolved = Vec::with_capacity(items.len());
        for item in items {
            match resolve_anchor(&item.anchor, element_frames) {
                AnchorResolution::Resolved(rect) => {
                    if first_target_rect.is_none() {
                        first_target_rect = Some(rect);
                    }
                    resolved.push(ResolvedAnnotation {
                        id: item.id,
                        shape: item.shape,
                        rect,
                        label: item.label,
                        tone: item.tone,
                        ttl: Duration::from_millis(u64::from(item.ttl_ms)),
                        pin: pin_window,
                    });
                }
                AnchorResolution::Stale => {
                    stale_anchors += 1;
                }
            }
        }
        host.set_annotations(&key, resolved);
    }

    if let Some(hud) = input.hud_text {
        host.set_hud_text(
            &key,
            ResolvedHudText {
                text: hud.text,
                placement: hud.placement,
                ttl: Duration::from_millis(u64::from(hud.ttl_ms)),
                target_rect: first_target_rect,
            },
        );
    }

    let (active_annotations, hud_active) = host.annotation_counts(&key);
    let warnings = if stale_anchors > 0 {
        vec![ANCHOR_STALE_WARNING]
    } else {
        Vec::new()
    };

    Ok(OverlayOutcome {
        session_key: key,
        output: OverlayOutput {
            mode: *mode,
            active_annotations,
            hud_active,
            capture_exclusion_supported: capture_exclusion_supported(host),
        },
        stale_anchors,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::journal::Journal;
    use cua_driver_contract::{
        OverlayAnnotationInput, OverlayHudPlacement, OverlayHudTextInput, OverlayShape, OverlayTone,
    };
    use cua_driver_core::live_telemetry::{
        flush_telemetry_sink, LiveProfile, LiveWideEvent, LIVE_WIDE_EVENT_SCHEMA_VERSION,
    };
    use cursor_overlay::CursorConfig;

    static TEST_OVERLAY_HOST: OverlayHost = OverlayHost::new();

    fn test_host() -> &'static OverlayHost {
        TEST_OVERLAY_HOST.init(CursorConfig::default());
        &TEST_OVERLAY_HOST
    }

    #[test]
    fn resolve_anchor_validates_rect_and_flags_stale_element_tokens() {
        let mut frames = BTreeMap::new();
        frames.insert("s1:0".to_owned(), [10.0, 20.0, 120.0, 32.0]);
        frames.insert("s1:1".to_owned(), [0.0, 0.0, 0.0, 20.0]);

        assert_eq!(
            resolve_anchor(
                &OverlayAnchor::ElementToken {
                    element_token: "s1:0".into()
                },
                &frames
            ),
            AnchorResolution::Resolved([10.0, 20.0, 120.0, 32.0])
        );
        assert_eq!(
            resolve_anchor(
                &OverlayAnchor::ElementToken {
                    element_token: "s1:1".into()
                },
                &frames
            ),
            AnchorResolution::Stale
        );
        assert_eq!(
            resolve_anchor(
                &OverlayAnchor::ElementToken {
                    element_token: "s1:99".into()
                },
                &frames
            ),
            AnchorResolution::Stale
        );
        assert_eq!(
            resolve_anchor(
                &OverlayAnchor::Rect {
                    rect: [5.0, 6.0, 40.0, 20.0]
                },
                &frames
            ),
            AnchorResolution::Resolved([5.0, 6.0, 40.0, 20.0])
        );
    }

    #[test]
    fn apply_renders_resolved_annotations_flags_stale_tokens_and_tracks_mode() {
        let host = test_host();
        let mut mode = OverlayMode::Act;
        let mut frames = BTreeMap::new();
        frames.insert("s7:2".to_owned(), [100.0, 200.0, 80.0, 30.0]);

        let input = OverlayInput {
            session: Some("demo".into()),
            mode: Some(OverlayMode::Guide),
            annotate: Some(vec![
                OverlayAnnotationInput {
                    id: "ok-btn".into(),
                    shape: OverlayShape::Box,
                    anchor: OverlayAnchor::ElementToken {
                        element_token: "s7:2".into(),
                    },
                    label: Some("Click Submit".into()),
                    tone: OverlayTone::Focus,
                    ttl_ms: 4_000,
                },
                OverlayAnnotationInput {
                    id: "gone-btn".into(),
                    shape: OverlayShape::Circle,
                    anchor: OverlayAnchor::ElementToken {
                        element_token: "s7:404".into(),
                    },
                    label: Some("Missing".into()),
                    tone: OverlayTone::Warning,
                    ttl_ms: 4_000,
                },
            ]),
            hud_text: Some(OverlayHudTextInput {
                text: "Step 1: confirm details".into(),
                placement: OverlayHudPlacement::TopCenter,
                ttl_ms: 5_000,
            }),
            clear: false,
        };

        let outcome = apply(host, "scope-a", &mut mode, Some(99), &frames, input).unwrap();
        assert_eq!(mode, OverlayMode::Guide);
        assert_eq!(outcome.output.mode, OverlayMode::Guide);
        assert_eq!(outcome.output.active_annotations, 1);
        assert!(outcome.output.hud_active);
        assert_eq!(outcome.stale_anchors, 1);
        assert_eq!(outcome.warnings, vec![ANCHOR_STALE_WARNING]);

        let cleared = apply(
            host,
            "scope-a",
            &mut mode,
            None,
            &frames,
            OverlayInput {
                session: Some("demo".into()),
                mode: Some(OverlayMode::Act),
                clear: true,
                ..OverlayInput::default()
            },
        )
        .unwrap();
        assert_eq!(mode, OverlayMode::Act);
        assert_eq!(cleared.output.active_annotations, 0);
        assert!(!cleared.output.hud_active);
    }

    #[test]
    fn ff3_overlay_hud_text_and_labels_never_leak_into_telemetry() {
        let host = test_host();
        let dir = tempfile::tempdir().unwrap();
        let jsonl_path = dir.path().join("overlay-telemetry.jsonl");

        let secrets = [
            "sk-live-OVERLAY_SECRET_TOKEN_987654",
            "P@ss\"w\\ord\t'<>!&456",
            "MậtKhẩuHUD_TiếngViệt_🔐_2026",
            "Bearer eyJhbGciOiJIUzI1NiJ9.hudPayload.sig",
        ];

        let frames = BTreeMap::new();
        let mut mode = OverlayMode::Act;

        for (idx, secret) in secrets.iter().enumerate() {
            let input = OverlayInput {
                session: Some(format!("ff3-{idx}")),
                mode: Some(OverlayMode::Guide),
                annotate: Some(vec![OverlayAnnotationInput {
                    id: "secret-box".into(),
                    shape: OverlayShape::Highlight,
                    anchor: OverlayAnchor::Rect {
                        rect: [12.0, 24.0, 140.0, 40.0],
                    },
                    label: Some((*secret).to_owned()),
                    tone: OverlayTone::Danger,
                    ttl_ms: 4_000,
                }]),
                hud_text: Some(OverlayHudTextInput {
                    text: (*secret).to_owned(),
                    placement: OverlayHudPlacement::BottomCenter,
                    ttl_ms: 5_000,
                }),
                clear: false,
            };

            let outcome = apply(host, "ff3-scope", &mut mode, None, &frames, input).unwrap();
            let mut log = Journal::new(0);
            log.set_profile(LiveProfile::RealtimeCopilot);
            log.set_telemetry_path_override(Some(jsonl_path.clone()));
            log.outcome_mut().overlay_exclusion_status = current_exclusion_status(host);
            log.push(outcome.to_json_value().to_string());
            let reply = log.finish(None);

            assert!(reply.get("structuredContent").is_none());
            let escaped = serde_json::to_string(secret).unwrap();
            let escaped_inner = &escaped[1..escaped.len() - 1];

            let meta_str = reply["_meta"]["ai.cua/live"].to_string();
            assert!(
                !meta_str.contains(secret) && !meta_str.contains(escaped_inner),
                "secret leaked into _meta[ai.cua/live]: {meta_str}"
            );
            let full_reply_str = reply.to_string();
            assert!(
                !full_reply_str.contains(secret) && !full_reply_str.contains(escaped_inner),
                "secret leaked into overlay tool response: {full_reply_str}"
            );

            host.clear_annotations(&outcome.session_key);
        }

        assert!(flush_telemetry_sink(Duration::from_secs(2)));
        let jsonl = std::fs::read_to_string(&jsonl_path).unwrap();
        let lines: Vec<&str> = jsonl.lines().collect();
        assert_eq!(lines.len(), secrets.len());
        for (line, secret) in lines.iter().zip(secrets.iter()) {
            let escaped = serde_json::to_string(secret).unwrap();
            let escaped_inner = &escaped[1..escaped.len() - 1];
            assert!(
                !line.contains(secret) && !line.contains(escaped_inner),
                "secret leaked into JSONL telemetry line: {line}"
            );
            let decoded: LiveWideEvent = serde_json::from_str(line).unwrap();
            assert_eq!(decoded.schema_version, LIVE_WIDE_EVENT_SCHEMA_VERSION);
            assert_eq!(decoded.profile, LiveProfile::RealtimeCopilot);
        }
    }
}
