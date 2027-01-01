// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Asynchronous coordination bridge for `ReviewPause` confirmation gates
//! between `Live::run_plan` and `transport.rs`'s `tokio::select!` loop.
//!
//! Zero-PII (`FF-3`) invariant: [`ReviewPromptDescriptor::display_summary`] is
//! sanitized for local HUD display and `notifications/cua/review_required`
//! ONLY and must never be written into `_meta["ai.cua/live"]` or
//! `CUA_DRIVER_TELEMETRY_JSONL`.

use cua_driver_contract::{
    GuardRiskTier, OverlayTone, ReviewDecisionInput, ReviewPromptDescriptor,
    MAX_REVIEW_SUMMARY_CHARS, MAX_REVIEW_TIMEOUT_MS, MIN_REVIEW_TIMEOUT_MS,
};
use cua_driver_core::{
    live_telemetry::RiskTier,
    policy_guard::{risk_tier_to_guard_risk_tier, ActionKind},
    protocol::Request,
    user_takeover::TakeoverYield,
};
use cursor_overlay::{sanitize_overlay_text, ReviewHudRequest};
use std::time::Duration;
use tokio::sync::oneshot;

const MAX_PROMPT_LABEL_CHARS: usize = 80;
const REVIEW_TITLE_IRREVERSIBLE: &str = "Confirm sensitive action";
const REVIEW_TITLE_AMBIGUOUS: &str = "Review required";

/// Request sent from `Live::run_plan` to `transport.rs` to open a `ReviewPause`
/// confirmation gate and block dispatch until explicitly resolved.
pub(crate) struct ReviewRequest {
    /// Connection-scoped key so concurrent sessions never clear each other's HUD.
    pub session_key: String,
    /// Validated review descriptor emitted on `notifications/cua/review_required`.
    pub prompt: ReviewPromptDescriptor,
    /// Optional target control rect (`[x, y, width, height]`) for `NearTarget` HUD placement.
    pub target_rect: Option<[f64; 4]>,
    /// Hard fail-closed timeout enforced by `transport.rs`.
    pub timeout: Duration,
    /// Remaining unattempted actions in this batch if external takeover interrupts.
    pub unattempted_actions: usize,
    /// One-shot channel delivering the final resolution back to `run_plan`.
    pub reply: oneshot::Sender<ReviewResolution>,
}

/// Terminal outcome of a `ReviewPause` gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReviewResolution {
    Confirmed,
    Rejected,
    Timeout,
    ExternalTakeover(TakeoverYield),
    Cancelled,
}

/// Connection-scoped `ReviewPause` HUD session key.
pub(crate) fn review_session_key(connection_scope: &str) -> String {
    let clean: String = connection_scope
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .take(48)
        .collect();
    if clean.is_empty() {
        "review-live".to_owned()
    } else {
        format!("review-{clean}")
    }
}

/// Build a sanitized, contract-compliant [`ReviewPromptDescriptor`] for human
/// confirmation. `display_summary` is strictly capped at
/// [`MAX_REVIEW_SUMMARY_CHARS`] and stripped of control/ANSI sequences.
pub(crate) fn build_review_prompt(
    review_id: String,
    action: ActionKind,
    risk_tier: RiskTier,
    reason_code: &str,
    control_label: Option<&str>,
    expires_in_ms: u64,
) -> ReviewPromptDescriptor {
    let clean_label =
        control_label.and_then(|raw| sanitize_overlay_text(raw, MAX_PROMPT_LABEL_CHARS));
    let raw_summary = match clean_label {
        Some(label) => format!("{} \"{label}\" ({reason_code})", action.as_str()),
        None => format!("{} ({reason_code})", action.as_str()),
    };
    let display_summary = sanitize_overlay_text(&raw_summary, MAX_REVIEW_SUMMARY_CHARS)
        .unwrap_or_else(|| format!("{} ({reason_code})", action.as_str()));

    ReviewPromptDescriptor {
        review_id,
        action_kind: action.as_str().to_owned(),
        risk_tier: risk_tier_to_guard_risk_tier(risk_tier),
        reason_code: reason_code.to_owned(),
        expires_in_ms: expires_in_ms.clamp(MIN_REVIEW_TIMEOUT_MS, MAX_REVIEW_TIMEOUT_MS),
        display_summary,
    }
}

/// Build a [`ReviewHudRequest`] rendered on `cursor-overlay`'s topmost
/// `__cua_review::` tile.
pub(crate) fn build_review_hud_request(
    prompt: &ReviewPromptDescriptor,
    target_rect: Option<[f64; 4]>,
    ttl: Duration,
) -> ReviewHudRequest {
    let (tone, title) = match prompt.risk_tier {
        GuardRiskTier::IrreversibleWrite => (OverlayTone::Danger, REVIEW_TITLE_IRREVERSIBLE),
        _ => (OverlayTone::Warning, REVIEW_TITLE_AMBIGUOUS),
    };
    ReviewHudRequest {
        review_id: prompt.review_id.clone(),
        title: title.to_owned(),
        summary: prompt.display_summary.clone(),
        tone,
        target_rect,
        confirm_label: None,
        reject_label: None,
        ttl,
    }
}

/// Decode and validate a control-plane `cua/review_decision` JSON-RPC request.
pub(crate) fn parse_review_decision_request(req: &Request) -> Result<ReviewDecisionInput, String> {
    let mut params = req
        .params
        .clone()
        .ok_or_else(|| "missing review decision params".to_owned())?;
    if let Some(obj) = params.as_object_mut() {
        // Strip standard MCP request metadata if present; all other unknown
        // fields remain rejected by `ReviewDecisionInput`'s `deny_unknown_fields`.
        obj.remove("_meta");
    }
    let input: ReviewDecisionInput = serde_json::from_value(params)
        .map_err(|err| format!("invalid review decision params: {err}"))?;
    input
        .validate()
        .map_err(|err| format!("invalid review decision: {err}"))?;
    Ok(input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::journal::Journal;
    use crate::program::{Action, Control};
    use cua_driver_contract::{ReviewDecision, DEFAULT_REVIEW_TIMEOUT_MS};
    use cua_driver_core::live_telemetry::{
        flush_telemetry_sink, GuardTierInvoked, GuardVerdict, LiveMarksUs, LiveOutcomeMeta,
        LiveProfile, LiveWideEvent, RiskTier, LIVE_WIDE_EVENT_SCHEMA_VERSION,
    };
    use cua_driver_core::policy_guard::{
        ActionContext, ActionRiskPolicyEngine, ControlMetadata, GuardDisposition, ProcessContext,
        Tier1Evaluation,
    };
    use serde_json::json;
    use tokio::time::Instant;

    #[test]
    fn build_review_prompt_sanitizes_control_sequences_and_enforces_length_bounds() {
        let eval = Tier1Evaluation {
            risk_tier: RiskTier::IrreversibleWrite,
            disposition: GuardDisposition::RequireReview {
                reason_code: "irreversible_label",
            },
            reason_code: "irreversible_label",
            tier_invoked: GuardTierInvoked::Tier1,
        };
        let long_unicode = format!(
            "\x1b[31mDelete\x1b[0m\0\n\t {}",
            "Xóa_Dữ_Liệu_🔐_".repeat(30)
        );
        let prompt = build_review_prompt(
            "rev-123".to_owned(),
            ActionKind::Click,
            eval.risk_tier,
            eval.reason_code,
            Some(&long_unicode),
            DEFAULT_REVIEW_TIMEOUT_MS,
        );
        assert!(prompt.validate().is_ok());
        assert_eq!(prompt.review_id, "rev-123");
        assert_eq!(prompt.action_kind, "click");
        assert_eq!(prompt.risk_tier, GuardRiskTier::IrreversibleWrite);
        assert_eq!(prompt.reason_code, "irreversible_label");
        assert_eq!(prompt.expires_in_ms, DEFAULT_REVIEW_TIMEOUT_MS);
        assert!(!prompt.display_summary.contains('\x1b'));
        assert!(!prompt.display_summary.contains('\0'));
        assert!(!prompt.display_summary.contains('\n'));
        assert!(prompt.display_summary.chars().count() <= MAX_REVIEW_SUMMARY_CHARS);
        assert!(prompt.display_summary.contains("click"));
        assert!(prompt.display_summary.contains("Delete"));
    }

    #[test]
    fn build_review_hud_request_maps_tone_and_title_by_risk_tier() {
        let irrev_eval = Tier1Evaluation {
            risk_tier: RiskTier::IrreversibleWrite,
            disposition: GuardDisposition::RequireReview {
                reason_code: "irreversible_label",
            },
            reason_code: "irreversible_label",
            tier_invoked: GuardTierInvoked::Tier1,
        };
        let irrev_prompt = build_review_prompt(
            "rev-irrev".to_owned(),
            ActionKind::Click,
            irrev_eval.risk_tier,
            irrev_eval.reason_code,
            Some("Delete"),
            15_000,
        );
        let irrev_hud = build_review_hud_request(
            &irrev_prompt,
            Some([10.0, 20.0, 100.0, 30.0]),
            Duration::from_millis(15_000),
        );
        assert_eq!(irrev_hud.tone, OverlayTone::Danger);
        assert_eq!(irrev_hud.title, REVIEW_TITLE_IRREVERSIBLE);
        assert_eq!(irrev_hud.target_rect, Some([10.0, 20.0, 100.0, 30.0]));

        let ambig_eval = Tier1Evaluation {
            risk_tier: RiskTier::AmbiguousWrite,
            disposition: GuardDisposition::RequireReview {
                reason_code: "blind_pixel_action",
            },
            reason_code: "blind_pixel_action",
            tier_invoked: GuardTierInvoked::Tier1,
        };
        let ambig_prompt = build_review_prompt(
            "rev-ambig".to_owned(),
            ActionKind::Click,
            ambig_eval.risk_tier,
            ambig_eval.reason_code,
            None,
            15_000,
        );
        let ambig_hud = build_review_hud_request(&ambig_prompt, None, Duration::from_millis(15_000));
        assert_eq!(ambig_hud.tone, OverlayTone::Warning);
        assert_eq!(ambig_hud.title, REVIEW_TITLE_AMBIGUOUS);
    }

    #[test]
    fn parse_review_decision_request_accepts_valid_and_rejects_unknown_or_empty_fields() {
        let ok_req: Request = serde_json::from_value(json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "cua/review_decision",
            "params": {
                "review_id": "rev-abc",
                "decision": "confirm"
            }
        }))
        .unwrap();
        let parsed = parse_review_decision_request(&ok_req).unwrap();
        assert_eq!(parsed.review_id, "rev-abc");
        assert_eq!(parsed.decision, ReviewDecision::Confirm);

        // Modern MCP `_meta` envelope is tolerated.
        let modern_req: Request = serde_json::from_value(json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "cua/review_decision",
            "params": {
                "review_id": "rev-xyz",
                "decision": "reject",
                "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}
            }
        }))
        .unwrap();
        let parsed_modern = parse_review_decision_request(&modern_req).unwrap();
        assert_eq!(parsed_modern.decision, ReviewDecision::Reject);

        // Unknown fields must be rejected.
        let unknown_req: Request = serde_json::from_value(json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "cua/review_decision",
            "params": {
                "review_id": "rev-abc",
                "decision": "confirm",
                "unexpected_field": true
            }
        }))
        .unwrap();
        assert!(parse_review_decision_request(&unknown_req).is_err());

        // Empty review_id must be rejected.
        let empty_id_req: Request = serde_json::from_value(json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "cua/review_decision",
            "params": {
                "review_id": "   ",
                "decision": "reject"
            }
        }))
        .unwrap();
        assert!(parse_review_decision_request(&empty_id_req).is_err());
    }

    #[test]
    fn ff3_review_prompt_and_tier1_telemetry_never_leak_secrets() {
        let engine = ActionRiskPolicyEngine::default_copilot();
        let dir = tempfile::tempdir().unwrap();
        let jsonl_path = dir.path().join("review-ff3.jsonl");

        let secrets = [
            "sk-live-SECRET-999",
            "MậtKhẩuReview_🔐_2026",
            "tok=SECRET_SESSION_42",
        ];

        for (idx, secret) in secrets.iter().enumerate() {
            let label = format!("Delete {secret}");
            let title = format!("Payroll Admin - {secret}");
            let url = format!("https://checkout.example.com/pay?{secret}");
            let ctx = ActionContext {
                action: ActionKind::Click,
                control: ControlMetadata {
                    label: Some(&label),
                    role: Some("button"),
                    automation_id: Some("btn-delete"),
                    menu_path: &[],
                    key_or_shortcut: None,
                    is_password: false,
                },
                process: ProcessContext {
                    process_name: Some("browser"),
                    bundle_id: None,
                    window_title: Some(&title),
                    browser_url: Some(&url),
                    bounded_manifest: false,
                    untrusted_trigger: false,
                },
                is_blind_pixel_action: false,
            };

            let eval = engine.evaluate(&ctx);
            assert_eq!(eval.risk_tier, RiskTier::IrreversibleWrite);
            assert!(matches!(
                eval.disposition,
                GuardDisposition::RequireReview { .. }
            ));

            // Construct the human-facing prompt (intentionally carries sanitized label).
            let prompt = build_review_prompt(
                format!("rev-ff3-{idx}"),
                ActionKind::Click,
                eval.risk_tier,
                eval.reason_code,
                Some(&label),
                DEFAULT_REVIEW_TIMEOUT_MS,
            );
            assert!(prompt.validate().is_ok());

            // Simulate the Journal recording only zero-PII marks & enums.
            let mut log = Journal::new(1);
            log.set_profile(LiveProfile::RealtimeCopilot);
            log.set_telemetry_path_override(Some(jsonl_path.clone()));
            let action = Action::Click(Control::Row(0));
            log.begin(&action);
            log.mark_policy_checked(Instant::now());
            {
                let out = log.outcome_mut();
                out.risk_tier = Some(eval.risk_tier);
                out.guard_tier_invoked = eval.tier_invoked;
                out.guard_verdict = Some(GuardVerdict::ReviewRejected);
            }
            log.mark_review_resolved(Instant::now());
            log.set_error_code("review_rejected");
            log.fail("Action 1 (click) rejected at ReviewPause. No input sent.");
            log.receipt(false);

            let reply = log.finish(None);
            assert!(reply.get("structuredContent").is_none());

            let escaped = serde_json::to_string(secret).unwrap();
            let escaped_inner = &escaped[1..escaped.len() - 1];
            let meta_str = reply["_meta"]["ai.cua/live"].to_string();
            assert!(
                !meta_str.contains(secret)
                    && !meta_str.contains(escaped_inner)
                    && !meta_str.contains(&prompt.display_summary),
                "secret or display_summary leaked into _meta[ai.cua/live]: {meta_str}"
            );

            let timeline = &reply["_meta"]["ai.cua/live"]["timeline"];
            let marks: LiveMarksUs = serde_json::from_value(timeline["marks_us"].clone()).unwrap();
            let outcome: LiveOutcomeMeta =
                serde_json::from_value(timeline["outcome"].clone()).unwrap();
            assert!(marks.policy_checked_us.is_some_and(|t4| t4 >= 0));
            assert!(marks
                .review_resolved_us
                .is_some_and(|t5| t5 >= marks.policy_checked_us.unwrap()));
            assert_eq!(outcome.risk_tier, Some(RiskTier::IrreversibleWrite));
            assert_eq!(outcome.guard_tier_invoked, GuardTierInvoked::Tier1);
            assert_eq!(outcome.guard_verdict, Some(GuardVerdict::ReviewRejected));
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
            assert_eq!(decoded.outcome.risk_tier, Some(RiskTier::IrreversibleWrite));
            assert_eq!(decoded.outcome.guard_tier_invoked, GuardTierInvoked::Tier1);
            assert_eq!(
                decoded.outcome.guard_verdict,
                Some(GuardVerdict::ReviewRejected)
            );
            assert!(decoded.marks_us.policy_checked_us.is_some());
            assert!(decoded.marks_us.review_resolved_us.is_some());
        }
    }
}
