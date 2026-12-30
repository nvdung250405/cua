// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! One call's evidence survives dropping the in-flight future. Never copy
//! arguments, app text or pixels into the timeline. A successful receipt
//! means the SDK returned OK, not that the app achieved the intended effect.

use super::{program::Action, text, Camera, View};
use cua_driver_contract::{ActionCommit, ActionEffect, ActionEvidenceKind, ActionResult};
use cua_driver_core::live_telemetry::{
    emit_wide_event_to_path, signed_offset_us, telemetry_jsonl_path_from_env, CaptureBackend,
    LiveMarksUs, LiveOs, LiveOutcomeMeta, LiveProfile, LiveWideEvent,
    LIVE_WIDE_EVENT_SCHEMA_VERSION,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio::{sync::mpsc, time::Instant};

#[derive(Serialize)]
struct Step {
    action: &'static str,
    start_ms: u64,
    end_ms: Option<u64>,
    ok: Option<bool>,
}

pub(super) struct Journal {
    pub content: Vec<Value>,
    pub progress: Option<mpsc::Sender<(usize, bool)>>,
    pub failed: bool,
    requested: usize,
    start: Instant,
    steps: Vec<Step>,
    unconfirmed: bool,
    window_change_ms: Option<u64>,
    pub history: Option<Value>,
    browser_error: Option<Value>,
    marks_us: LiveMarksUs,
    outcome: LiveOutcomeMeta,
    profile: LiveProfile,
    #[cfg(test)]
    telemetry_path_override: Option<Option<PathBuf>>,
}

impl Journal {
    pub fn new(requested: usize) -> Self {
        Self {
            requested,
            progress: None,
            content: vec![],
            failed: false,
            start: Instant::now(),
            steps: vec![],
            unconfirmed: false,
            window_change_ms: None,
            history: None,
            browser_error: None,
            marks_us: LiveMarksUs {
                action_admitted_us: Some(0),
                ..LiveMarksUs::default()
            },
            outcome: LiveOutcomeMeta::default(),
            profile: LiveProfile::TurnBased,
            #[cfg(test)]
            telemetry_path_override: None,
        }
    }

    pub fn push(&mut self, message: impl AsRef<str>) {
        self.content.push(text(message));
    }

    pub fn fail(&mut self, message: impl AsRef<str>) {
        self.failed = true;
        self.push(message);
    }

    fn elapsed(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    // Previews can have arrived while the model was thinking. Use a
    // signed offset so those reads don't look like action consequences.
    pub fn offset(&self, at: Instant) -> i64 {
        if at < self.start {
            -((self.start - at).as_millis() as i64)
        } else {
            (at - self.start).as_millis() as i64
        }
    }

    /// Signed microsecond offset of `at` relative to `Journal::start`.
    pub fn offset_us(&self, at: Instant) -> i64 {
        signed_offset_us(self.start.into_std(), at.into_std())
    }

    pub fn mark_frame_captured(&mut self, at: Instant) {
        let offset = self.offset_us(at);
        self.marks_us.frame_captured_us = Some(offset);
    }

    pub fn mark_frame_captured_if_unset(&mut self, at: Instant) {
        if self.marks_us.frame_captured_us.is_none() {
            self.mark_frame_captured(at);
        }
    }

    pub fn mark_media_enqueued(&mut self, at: Instant) {
        let offset = self.offset_us(at);
        self.marks_us.media_enqueued_us = Some(offset);
    }

    #[allow(dead_code)]
    pub fn mark_model_first_token(&mut self, offset_us: i64) {
        self.marks_us.model_first_token_us = Some(offset_us);
    }

    #[allow(dead_code)]
    pub fn mark_policy_checked(&mut self, at: Instant) {
        let offset = self.offset_us(at);
        self.marks_us.policy_checked_us = Some(offset);
    }

    #[allow(dead_code)]
    pub fn mark_review_resolved(&mut self, at: Instant) {
        let offset = self.offset_us(at);
        self.marks_us.review_resolved_us = Some(offset);
    }

    pub fn mark_os_dispatched(&mut self, at: Instant) {
        let offset = self.offset_us(at);
        self.marks_us.os_dispatched_us = Some(offset);
    }

    pub fn os_dispatched_us(&self) -> Option<i64> {
        self.marks_us.os_dispatched_us
    }

    pub fn mark_ui_repainted(&mut self, at: Instant) {
        let offset = self.offset_us(at);
        self.marks_us.ui_repainted_us = Some(offset);
    }

    pub fn mark_ui_repainted_if_unset(&mut self, at: Instant) {
        if self.marks_us.ui_repainted_us.is_none() {
            self.mark_ui_repainted(at);
        }
    }

    pub fn add_dropped_preview_frames(&mut self, dropped: u64) {
        self.outcome.dropped_preview_frames =
            self.outcome.dropped_preview_frames.saturating_add(dropped);
    }

    pub fn outcome_mut(&mut self) -> &mut LiveOutcomeMeta {
        &mut self.outcome
    }

    pub fn set_profile(&mut self, profile: LiveProfile) {
        self.profile = profile;
    }

    pub fn unattempted(&self) -> usize {
        self.requested.saturating_sub(self.steps.len())
    }

    /// Record a static, zero-PII structured error code inside `_meta["ai.cua/live"]["error"]`.
    pub fn set_error_code(&mut self, code: &'static str) {
        self.browser_error
            .get_or_insert_with(|| json!({"code": code}));
    }

    #[cfg(test)]
    pub fn set_telemetry_path_override(&mut self, path: Option<PathBuf>) {
        self.telemetry_path_override = Some(path);
    }

    fn resolve_sink_path(&self) -> Option<PathBuf> {
        #[cfg(test)]
        if let Some(override_path) = &self.telemetry_path_override {
            return override_path.clone();
        }
        telemetry_jsonl_path_from_env()
    }

    pub fn windows_changed(&mut self) {
        if self.window_change_ms.is_none() {
            self.window_change_ms = Some(self.elapsed());
        }
    }

    pub fn begin(&mut self, action: &Action) {
        self.begin_step(action.name());
    }

    pub fn begin_step(&mut self, action: &'static str) {
        self.steps.push(Step {
            action,
            start_ms: self.elapsed(),
            end_ms: None,
            ok: None,
        });
    }

    pub fn browser_failure(&mut self, code: &str, step: Option<usize>, message: String) {
        self.browser_error
            .get_or_insert_with(|| json!({"code":code,"step":step}));
        self.fail(message);
    }

    pub fn receipt(&mut self, ok: bool) {
        let now = Instant::now();
        let end = now.saturating_duration_since(self.start).as_millis() as u64;
        let step = self.steps.last_mut().expect("dispatch before receipt");
        step.end_ms = Some(end);
        step.ok = Some(ok);
        let is_expect = step.action == "expect";
        if !is_expect {
            let offset = self.offset_us(now);
            self.marks_us.os_dispatched_us = Some(offset);
        }
        self.failed |= !ok;
        if let Some(tx) = &self.progress {
            let _ = tx.try_send((self.steps.len(), ok));
        }
    }

    /// Only the typed SDK result can confirm an effect. In particular, a
    /// successful run_steps envelope alone says nothing about readback.
    pub fn action(&mut self, action: &Action, result: Option<&ActionResult>, step: &Value) {
        let commit = step["committed"].as_str().and_then(ActionCommit::from_wire);
        let (status, unconfirmed) = match (result.map(|r| r.effect), commit) {
            _ if matches!(action, Action::Expect(_)) => ("ok", false),
            (_, Some(ActionCommit::NotCommitted)) => ("sent (not committed)", true),
            (_, Some(ActionCommit::Unproven)) => ("sent (commit unproven)", true),
            (Some(ActionEffect::SuspectedNoop), _) => ("sent (possible no-op)", true),
            (Some(ActionEffect::Confirmed), Some(ActionCommit::Committed)) => {
                ("ok (committed)", false)
            }
            (Some(ActionEffect::Confirmed), _) => {
                if result
                    .and_then(|r| r.evidence.as_ref())
                    .is_some_and(|evidence| {
                        evidence
                            .iter()
                            .any(|e| e.kind == ActionEvidenceKind::ValueReadback)
                    })
                {
                    ("ok (read back)", false)
                } else {
                    ("ok", false)
                }
            }
            _ => ("sent", true),
        };
        self.unconfirmed |= unconfirmed;
        let row = action.row().map(|i| format!(" [{i}]")).unwrap_or_default();
        self.push(format!(
            "{}. {}{row} {status}",
            self.steps.len(),
            action.name()
        ));
    }

    pub fn completed_input(&self) -> bool {
        !self.failed
            && self.steps.len() == self.requested
            && self.steps.iter().all(|step| step.ok == Some(true))
            && self.steps.iter().any(|step| step.action != "expect")
    }

    pub fn finish(mut self, ready: Option<(&View, &Camera)>) -> Value {
        let attempted = self.steps.len();
        let completed = self
            .steps
            .iter()
            .filter(|step| step.ok == Some(true))
            .count();
        let missing = self.steps.last().is_some_and(|step| step.ok.is_none());
        let unattempted = self.requested - attempted;
        if self.unconfirmed {
            let advice = if ready.is_some() {
                "Sent = outcome unconfirmed. Check the attached view. Do not repeat one-time actions."
            } else {
                "Outcome unconfirmed. Do not repeat one-time actions."
            };
            self.content.insert(0, text(advice));
        }
        if self.failed && self.requested > 0 {
            let status = if attempted == 0 {
                "No actions sent.".to_owned()
            } else {
                let caution = if missing {
                    "Missing receipt. Last action may have run."
                } else {
                    "Check effects before retrying."
                };
                format!(
                    "{completed}/{} OK, {unattempted} unattempted. {caution}",
                    self.requested
                )
            };
            self.content.insert(0, text(status));
        }
        let duration_ms = self.elapsed();
        if let Some(path) = self.resolve_sink_path() {
            let event = LiveWideEvent {
                schema_version: LIVE_WIDE_EVENT_SCHEMA_VERSION,
                profile: self.profile,
                os: LiveOs::current(),
                capture_backend: ready.map(|(_, c)| CaptureBackend::from_camera_backend(c.backend)),
                view: ready.map(|(v, _)| v.id),
                window: ready.map(|(v, _)| v.window),
                requested: self.requested,
                attempted,
                completed,
                unattempted,
                missing_receipt: missing,
                is_error: self.failed,
                duration_ms,
                marks_us: self.marks_us,
                outcome: self.outcome,
            };
            emit_wide_event_to_path(path, &event);
        }
        // Some clients replace all text blocks with structuredContent.
        // Keep receipts, control indices and image labels in content.
        let mut result = json!({"content":self.content,"isError":self.failed,
            "_meta":{"ai.cua/live":{
                "view":ready.map(|(v, _)| v.id), "window":ready.map(|(v, _)| v.window),
                "source":ready.map(|(_, c)| c.backend),
                "requested":self.requested, "attempted":attempted, "completed":completed,
                "unattempted":unattempted, "missing_receipt":missing,
                "timeline":{
                    "duration_ms":duration_ms, "steps":self.steps,
                    "window_change_ms":self.window_change_ms, "history":self.history,
                    "marks_us":self.marks_us, "outcome":self.outcome
                }
            }}
        });
        if let Some(error) = self.browser_error {
            result["_meta"]["ai.cua/live"]["error"] = error;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browser_batch_keeps_the_first_error_and_skipped_step_count() {
        let mut log = Journal::new(3);
        log.begin_step("eval");
        log.receipt(true);
        log.begin_step("cdp");
        log.receipt(false);
        log.browser_failure("command_failed", Some(2), "denied".into());
        log.browser_failure("observe", None, "tab closed".into());
        let reply = log.finish(None);
        let meta = &reply["_meta"]["ai.cua/live"];
        assert_eq!(meta["unattempted"], 1);
        assert_eq!(meta["completed"], 1);
        assert_eq!(meta["error"], json!({"code":"command_failed","step":2}));
        assert_eq!(meta["timeline"]["steps"][1]["ok"], false);
    }

    #[test]
    fn receipts_use_typed_evidence_and_never_echo_platform_success_messages() {
        let readback: ActionResult = serde_json::from_value(json!({
            "effect":"confirmed", "route":"accessibility",
            "evidence":[{"kind":"value_readback","detail":"private value"}]
        }))
        .unwrap();
        let edit: Action =
            serde_json::from_value(json!({"set":{"row":0,"value":"private value"}})).unwrap();
        let mut log = Journal::new(5);
        for (result, verdict) in [
            (Some(&readback), None),
            (Some(&readback), Some("committed")),
            (Some(&readback), Some("not_committed")),
            (Some(&readback), Some("unproven")),
            (None, None),
        ] {
            log.begin(&edit);
            log.action(
                &edit,
                result,
                &json!({"message":"private value","committed":verdict}),
            );
            log.receipt(true);
        }
        assert_eq!(log.content[0]["text"], "1. set [0] ok (read back)");
        assert_eq!(log.content[1]["text"], "2. set [0] ok (committed)");
        assert_eq!(log.content[2]["text"], "3. set [0] sent (not committed)");
        assert_eq!(log.content[3]["text"], "4. set [0] sent (commit unproven)");
        assert_eq!(log.content[4]["text"], "5. set [0] sent");
        let reply = log.finish(None).to_string();
        assert!(!reply.contains("private value"));
        assert_eq!(reply.matches("Do not repeat").count(), 1);
        assert!(!reply.contains("attached view"));
    }

    #[test]
    fn failure_after_dispatch_keeps_receipts_and_separates_unknown_from_unsent() {
        let mut journal = Journal::new(4);
        let before = journal.start - std::time::Duration::from_millis(500);
        assert_eq!(journal.offset(before), -500);
        journal.begin(&Action::Key("tab".into()));
        journal.push("Action 1: recorded");
        journal.receipt(true);
        journal.begin(&Action::Expect("sensitive value".into()));
        journal.fail("connection closed");
        let mut reply = journal.finish(None);
        assert_eq!(reply["isError"], true);
        assert_eq!(reply["content"][1]["text"], "Action 1: recorded");
        assert_eq!(reply["content"][2]["text"], "connection closed");
        let info = &mut reply["_meta"]["ai.cua/live"];
        let timeline = info.as_object_mut().unwrap().remove("timeline").unwrap();
        assert_eq!(
            *info,
            json!({
                "requested":4, "attempted":2, "completed":1, "unattempted":2,
                "missing_receipt":true, "view":null, "window":null, "source":null
            })
        );
        let steps = timeline["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0]["ok"], true);
        assert_eq!(steps[1]["action"], "expect");
        assert_eq!(steps[1]["end_ms"], Value::Null);
        assert_eq!(steps[1]["ok"], Value::Null);
        assert!(!timeline.to_string().contains("sensitive value"));
        assert!(reply.get("structuredContent").is_none());
    }

    #[test]
    fn ff3_zero_pii_fuzz_and_property_gate_across_untrusted_surfaces_and_jsonl_sink() {
        use cua_driver_core::live_telemetry::{
            flush_telemetry_sink, GuardTierInvoked, OverlayExclusionStatus,
        };
        use std::time::Duration;

        let long_secret = format!("LONG_SECRET_{}", "Z9x!".repeat(120));
        let secrets: Vec<&str> = vec![
            "sk-live-SUPER_SECRET_TOKEN_987654321",
            "P@ss\"w\\ord\n\t'<>!&123",
            "MậtKhẩuBíMật_TiếngViệt_🔐_2026",
            "Bearer eyJhbGciOiJIUzI1NiJ9.secretPayload.sig123",
            &long_secret,
        ];

        let dir = tempfile::tempdir().unwrap();
        let jsonl_path = dir.path().join("wide-events.jsonl");

        for secret in &secrets {
            let mut log = Journal::new(5);
            log.telemetry_path_override = Some(Some(jsonl_path.clone()));
            let pre_turn_capture = log.start - Duration::from_micros(42_500);
            log.mark_frame_captured(pre_turn_capture);
            log.mark_media_enqueued(log.start - Duration::from_micros(41_000));
            log.add_dropped_preview_frames(2);

            let readback: ActionResult = serde_json::from_value(json!({
                "effect": "confirmed",
                "route": "accessibility",
                "evidence": [{"kind": "value_readback", "detail": secret}]
            }))
            .unwrap();
            let step_payload = json!({
                "message": secret,
                "committed": "committed"
            });

            let actions: Vec<Action> = vec![
                serde_json::from_value(json!({"set": {"row": 0, "value": secret}})).unwrap(),
                serde_json::from_value(json!({"type": {"row": 1, "value": secret}})).unwrap(),
                serde_json::from_value(json!({"insert": secret})).unwrap(),
                serde_json::from_value(json!({"expect": secret})).unwrap(),
            ];
            for action in &actions {
                log.begin(action);
                log.action(action, Some(&readback), &step_payload);
                log.receipt(true);
            }
            log.mark_ui_repainted(Instant::now());
            log.browser_failure("command_failed", Some(5), (*secret).to_owned());

            let reply = log.finish(None);
            assert!(reply.get("structuredContent").is_none());

            let meta_str = reply["_meta"]["ai.cua/live"].to_string();
            let escaped_secret = serde_json::to_string(secret).unwrap();
            let escaped_inner = &escaped_secret[1..escaped_secret.len() - 1];
            assert!(
                !meta_str.contains(secret) && !meta_str.contains(escaped_inner),
                "secret leaked into _meta[ai.cua/live]: {meta_str}"
            );

            // Check marks & defaults inside timeline.
            let timeline = &reply["_meta"]["ai.cua/live"]["timeline"];
            let marks: LiveMarksUs = serde_json::from_value(timeline["marks_us"].clone()).unwrap();
            let outcome: LiveOutcomeMeta =
                serde_json::from_value(timeline["outcome"].clone()).unwrap();
            assert_eq!(marks.action_admitted_us, Some(0));
            assert!(marks.frame_captured_us.is_some_and(|t0| t0 < 0));
            assert!(marks.media_enqueued_us.is_some_and(|t1| t1 < 0));
            assert!(marks.policy_checked_us.is_none());
            assert!(marks.review_resolved_us.is_none());
            assert!(marks.os_dispatched_us.is_some_and(|t6| t6 >= 0));
            assert!(marks
                .ui_repainted_us
                .is_some_and(|t7| t7 >= marks.os_dispatched_us.unwrap()));
            assert_eq!(outcome.guard_tier_invoked, GuardTierInvoked::None);
            assert!(!outcome.user_takeover_triggered);
            assert_eq!(
                outcome.overlay_exclusion_status,
                OverlayExclusionStatus::NotPresent
            );
            assert_eq!(outcome.dropped_preview_frames, 2);
        }

        assert!(flush_telemetry_sink(Duration::from_secs(2)));
        let jsonl = std::fs::read_to_string(&jsonl_path).unwrap();
        let lines: Vec<&str> = jsonl.lines().collect();
        assert_eq!(lines.len(), secrets.len());
        for (line, secret) in lines.iter().zip(secrets.iter()) {
            let escaped_secret = serde_json::to_string(secret).unwrap();
            let escaped_inner = &escaped_secret[1..escaped_secret.len() - 1];
            assert!(
                !line.contains(secret) && !line.contains(escaped_inner),
                "secret leaked into JSONL telemetry line: {line}"
            );
            let decoded: LiveWideEvent = serde_json::from_str(line).unwrap();
            assert_eq!(decoded.schema_version, LIVE_WIDE_EVENT_SCHEMA_VERSION);
            assert_eq!(decoded.requested, 5);
            assert_eq!(decoded.attempted, 4);
            assert_eq!(decoded.completed, 4);
            assert_eq!(decoded.unattempted, 1);
            assert_eq!(decoded.marks_us.action_admitted_us, Some(0));
            assert!(decoded.marks_us.os_dispatched_us.is_some_and(|t6| t6 >= 0));
        }
    }

    #[test]
    fn monotonic_marks_handle_reversed_instants_and_opt_out_performs_zero_io() {
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let unused_path = dir.path().join("must-not-be-created.jsonl");

        let mut log = Journal::new(1);
        log.telemetry_path_override = Some(None);
        // Simulate out-of-order / earlier Instant timestamps without panicking.
        let earlier = log.start - Duration::from_micros(9_000);
        log.mark_frame_captured(earlier);
        log.mark_ui_repainted(earlier);
        log.begin(&Action::Key("enter".into()));
        log.receipt(true);

        let reply = log.finish(None);
        let marks: LiveMarksUs =
            serde_json::from_value(reply["_meta"]["ai.cua/live"]["timeline"]["marks_us"].clone())
                .unwrap();
        assert_eq!(marks.frame_captured_us, Some(-9_000));
        assert_eq!(marks.ui_repainted_us, Some(-9_000));
        assert_eq!(marks.action_admitted_us, Some(0));
        assert!(marks.os_dispatched_us.is_some_and(|t6| t6 >= 0));
        assert!(!unused_path.exists());
    }
}
