// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! State machine for the single active `ReviewPause` confirmation HUD tile.
//!
//! Purely deterministic (callers pass `now: Instant`, zero OS syscalls) so
//! text sanitization, 1 Hz countdown ticks, TTL expiry, and parking behavior
//! are thoroughly testable in headless CI.

use std::time::{Duration, Instant};

use cua_driver_contract::{OverlayTone, MAX_REVIEW_ID_CHARS, MAX_REVIEW_TIMEOUT_MS};

use crate::annotations::is_valid_rect;
use crate::raster::sanitize_overlay_text;
use crate::SessionKey;

/// Synthetic [`SessionKey`] prefix for `ReviewPause` confirmation HUD tiles.
pub const REVIEW_HUD_TILE_PREFIX: &str = "__cua_review::";

/// Hard character limits applied to untrusted text rendered on the review card.
pub const MAX_REVIEW_TITLE_CHARS: usize = 64;
pub const MAX_REVIEW_SUMMARY_CHARS: usize = 160;
pub const MAX_REVIEW_BUTTON_LABEL_CHARS: usize = 24;

/// Default high-contrast button captions on the `ReviewPause` HUD.
pub const DEFAULT_REVIEW_CONFIRM_LABEL: &str = "Confirm";
pub const DEFAULT_REVIEW_REJECT_LABEL: &str = "Reject";

const DEFAULT_REVIEW_TITLE: &str = "Review Required";
const DEFAULT_REVIEW_SUMMARY: &str = "Confirm before continuing";

/// Build the synthetic tile key for one session's `ReviewPause` HUD.
pub fn review_hud_tile_key(session: &str) -> SessionKey {
    format!("{REVIEW_HUD_TILE_PREFIX}{session}")
}

/// Whether `key` identifies a synthetic `ReviewPause` HUD tile.
pub fn is_review_hud_tile_key(key: &str) -> bool {
    key.starts_with(REVIEW_HUD_TILE_PREFIX)
}

/// Request describing a `ReviewPause` confirmation banner to display.
#[derive(Debug, Clone, PartialEq)]
pub struct ReviewHudRequest {
    pub review_id: String,
    pub title: String,
    pub summary: String,
    pub tone: OverlayTone,
    pub target_rect: Option<[f64; 4]>,
    pub confirm_label: Option<String>,
    pub reject_label: Option<String>,
    pub ttl: Duration,
}

#[derive(Debug, Clone)]
struct ActiveReviewHud {
    session: SessionKey,
    review_id: String,
    title: String,
    summary: String,
    tone: OverlayTone,
    target_rect: Option<[f64; 4]>,
    confirm_label: String,
    reject_label: String,
    expires_at: Instant,
}

/// Snapshot copied out of [`crate::host::OverlayHost`]'s model for painting.
#[derive(Debug, Clone)]
pub(crate) struct ReviewHudSprite {
    pub tile_key: SessionKey,
    pub title: String,
    pub summary: String,
    pub remaining_secs: u64,
    pub tone: OverlayTone,
    pub target_rect: Option<[f64; 4]>,
    pub confirm_label: String,
    pub reject_label: String,
}

/// Manages at most one active `ReviewPause` HUD card and its 1 Hz countdown.
#[derive(Debug, Default)]
pub struct ReviewPauseHud {
    active: Option<ActiveReviewHud>,
}

impl ReviewPauseHud {
    pub const fn new() -> Self {
        Self { active: None }
    }

    /// Show or replace the active `ReviewPause` HUD for `session`.
    ///
    /// Returns `false` if `session` is empty or `req.ttl` is zero.
    pub fn show(&mut self, session: &str, req: ReviewHudRequest, now: Instant) -> bool {
        if session.is_empty() || req.ttl.is_zero() {
            return false;
        }
        let max_ttl = Duration::from_millis(MAX_REVIEW_TIMEOUT_MS);
        let ttl = req.ttl.min(max_ttl);
        let Some(expires_at) = now.checked_add(ttl) else {
            return false;
        };

        let review_id = sanitize_overlay_text(&req.review_id, MAX_REVIEW_ID_CHARS)
            .unwrap_or_else(|| "review".to_owned());
        let title = sanitize_overlay_text(&req.title, MAX_REVIEW_TITLE_CHARS)
            .unwrap_or_else(|| DEFAULT_REVIEW_TITLE.to_owned());
        let summary = sanitize_overlay_text(&req.summary, MAX_REVIEW_SUMMARY_CHARS)
            .unwrap_or_else(|| DEFAULT_REVIEW_SUMMARY.to_owned());
        let confirm_label = req
            .confirm_label
            .as_deref()
            .and_then(|label| sanitize_overlay_text(label, MAX_REVIEW_BUTTON_LABEL_CHARS))
            .unwrap_or_else(|| DEFAULT_REVIEW_CONFIRM_LABEL.to_owned());
        let reject_label = req
            .reject_label
            .as_deref()
            .and_then(|label| sanitize_overlay_text(label, MAX_REVIEW_BUTTON_LABEL_CHARS))
            .unwrap_or_else(|| DEFAULT_REVIEW_REJECT_LABEL.to_owned());
        let target_rect = req.target_rect.filter(|rect| is_valid_rect(*rect));

        self.active = Some(ActiveReviewHud {
            session: session.to_owned(),
            review_id,
            title,
            summary,
            tone: req.tone,
            target_rect,
            confirm_label,
            reject_label,
            expires_at,
        });
        true
    }

    /// Clear the active `ReviewPause` HUD (scoped to `session` when `Some`, or
    /// unconditionally when `None`). Returns `true` if a card was removed.
    pub fn clear(&mut self, session: Option<&str>) -> bool {
        match session {
            None => self.active.take().is_some(),
            Some(target) => {
                if self
                    .active
                    .as_ref()
                    .is_some_and(|active| active.session == target)
                {
                    self.active = None;
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Drop the active card once `now >= expires_at`.
    pub fn prune_expired(&mut self, now: Instant) -> bool {
        if self
            .active
            .as_ref()
            .is_some_and(|active| active.expires_at <= now)
        {
            self.active = None;
            true
        } else {
            false
        }
    }

    /// Ceiling whole seconds remaining (`15_000 ms` -> `15`, `1 ms` -> `1`,
    /// expired/none -> `0`).
    pub fn remaining_seconds(&self, now: Instant) -> u64 {
        let Some(active) = &self.active else {
            return 0;
        };
        let remaining = active.expires_at.saturating_duration_since(now);
        if remaining.is_zero() {
            return 0;
        }
        let secs = remaining.as_secs();
        if remaining.subsec_nanos() > 0 {
            secs.saturating_add(1)
        } else {
            secs
        }
    }

    /// Duration until the next 1 Hz countdown second change or exact expiry.
    /// Returns `None` when inactive so the overlay host thread parks with 0% CPU.
    pub fn next_tick(&self, now: Instant) -> Option<Duration> {
        let active = self.active.as_ref()?;
        let remaining = active.expires_at.saturating_duration_since(now);
        if remaining.is_zero() {
            return Some(Duration::ZERO);
        }
        let subsec = remaining.subsec_nanos();
        if subsec == 0 {
            Some(Duration::from_secs(1).min(remaining))
        } else {
            Some(Duration::from_nanos(u64::from(subsec)).min(remaining))
        }
    }

    /// True when a non-expired `ReviewPause` HUD is active at `now`.
    pub fn is_active(&self, now: Instant) -> bool {
        self.active
            .as_ref()
            .is_some_and(|active| active.expires_at > now)
    }

    /// Identifier of the active review card, if any.
    pub fn active_review_id(&self, now: Instant) -> Option<&str> {
        self.active
            .as_ref()
            .filter(|active| active.expires_at > now)
            .map(|active| active.review_id.as_str())
    }

    pub(crate) fn visible(&self, now: Instant) -> Option<ReviewHudSprite> {
        let active = self.active.as_ref()?;
        if active.expires_at <= now {
            return None;
        }
        Some(ReviewHudSprite {
            tile_key: review_hud_tile_key(&active.session),
            title: active.title.clone(),
            summary: active.summary.clone(),
            remaining_secs: self.remaining_seconds(now),
            tone: active.tone,
            target_rect: active.target_rect,
            confirm_label: active.confirm_label.clone(),
            reject_label: active.reject_label.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotations::is_annotation_or_hud_tile_key;

    fn sample_request(ttl: Duration) -> ReviewHudRequest {
        ReviewHudRequest {
            review_id: "rev-42".to_owned(),
            title: "Confirm irreversible action".to_owned(),
            summary: "Click Send button in Mail".to_owned(),
            tone: OverlayTone::Danger,
            target_rect: Some([300.0, 200.0, 120.0, 40.0]),
            confirm_label: None,
            reject_label: None,
            ttl,
        }
    }

    #[test]
    fn sanitization_and_defaults_bound_every_display_field() {
        let mut hud = ReviewPauseHud::new();
        let now = Instant::now();

        let req = ReviewHudRequest {
            review_id: "rev-1".to_owned(),
            title: format!("\x1b[31mAlert:\x1b[0m\0 {}", "T".repeat(120)),
            summary: format!("\x1b[1mSummary:\x1b[0m\0 {}", "S".repeat(240)),
            tone: OverlayTone::Warning,
            target_rect: Some([f64::NAN, 0.0, 50.0, 50.0]),
            confirm_label: Some(format!("\x1b[32m{}\x1b[0m", "A".repeat(40))),
            reject_label: Some("   \x1b[0m  ".to_owned()),
            ttl: Duration::from_secs(15),
        };
        assert!(hud.show("s1", req, now));
        assert_eq!(hud.active_review_id(now), Some("rev-1"));

        let sprite = hud.visible(now).expect("visible review sprite");
        assert!(is_review_hud_tile_key(&sprite.tile_key));
        assert!(is_annotation_or_hud_tile_key(&sprite.tile_key));
        assert!(!sprite.title.contains('\x1b') && !sprite.title.contains('\0'));
        assert_eq!(sprite.title.chars().count(), MAX_REVIEW_TITLE_CHARS);
        assert!(sprite.title.ends_with('…'));

        assert!(!sprite.summary.contains('\x1b') && !sprite.summary.contains('\0'));
        assert_eq!(sprite.summary.chars().count(), MAX_REVIEW_SUMMARY_CHARS);
        assert!(sprite.summary.ends_with('…'));

        assert_eq!(
            sprite.confirm_label.chars().count(),
            MAX_REVIEW_BUTTON_LABEL_CHARS
        );
        assert!(sprite.confirm_label.ends_with('…'));
        assert_eq!(sprite.reject_label, DEFAULT_REVIEW_REJECT_LABEL);
        assert_eq!(sprite.target_rect, None);
    }

    #[test]
    fn countdown_ticks_at_1hz_expires_cleanly_and_parks() {
        let mut hud = ReviewPauseHud::new();
        let t0 = Instant::now();
        assert_eq!(hud.next_tick(t0), None);
        assert!(!hud.show("", sample_request(Duration::from_secs(5)), t0));
        assert!(!hud.show("s1", sample_request(Duration::ZERO), t0));

        assert!(hud.show("s1", sample_request(Duration::from_millis(3_400)), t0));
        assert!(hud.is_active(t0));
        assert_eq!(hud.remaining_seconds(t0), 4);
        assert_eq!(hud.next_tick(t0), Some(Duration::from_millis(400)));

        let t1 = t0 + Duration::from_millis(400);
        assert!(!hud.prune_expired(t1));
        assert_eq!(hud.remaining_seconds(t1), 3);
        assert_eq!(hud.next_tick(t1), Some(Duration::from_secs(1)));

        let t2 = t0 + Duration::from_millis(3_399);
        assert!(!hud.prune_expired(t2));
        assert_eq!(hud.remaining_seconds(t2), 1);
        assert_eq!(hud.next_tick(t2), Some(Duration::from_millis(1)));

        let t3 = t0 + Duration::from_millis(3_400);
        assert!(hud.prune_expired(t3));
        assert!(!hud.is_active(t3));
        assert_eq!(hud.remaining_seconds(t3), 0);
        assert_eq!(hud.next_tick(t3), None);

        // Session-scoped clear only clears its own session; None clears any session.
        assert!(hud.show("s1", sample_request(Duration::from_secs(15)), t3));
        assert!(!hud.clear(Some("other")));
        assert!(hud.is_active(t3));
        assert!(hud.clear(Some("s1")));
        assert!(!hud.is_active(t3));
        assert_eq!(hud.next_tick(t3), None);
    }
}
