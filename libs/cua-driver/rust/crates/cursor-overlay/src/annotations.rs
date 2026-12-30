// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Overlay annotations and click-through HUD text state, kept separate from
//! [`crate::state::Cursors`].
//!
//! Nothing here reads the wall clock or touches OS APIs: callers pass
//! `now: Instant` so TTL expiry, bounds validation, sanitization, and eviction
//! are deterministic and trivially testable in headless CI.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use cua_driver_contract::{
    OverlayHudPlacement, OverlayShape, OverlayTone, MAX_ANNOTATION_TTL_MS, MAX_HUD_TTL_MS,
    MAX_OVERLAY_ANNOTATIONS, MAX_OVERLAY_ANNOTATION_ID_CHARS, MAX_OVERLAY_HUD_TEXT_CHARS,
    MAX_OVERLAY_LABEL_CHARS,
};

use crate::raster::sanitize_overlay_text;
use crate::SessionKey;

/// Synthetic [`SessionKey`] prefix for annotation tiles so they can never
/// collide with regular cursor session keys (including [`crate::DEFAULT_CURSOR_KEY`]).
pub const ANNOTATION_TILE_PREFIX: &str = "__cua_ann::";

/// Synthetic [`SessionKey`] prefix for HUD banner tiles.
pub const HUD_TILE_PREFIX: &str = "__cua_hud::";

/// Build the synthetic tile key for one session's annotation.
pub fn annotation_tile_key(session: &str, id: &str) -> SessionKey {
    format!("{ANNOTATION_TILE_PREFIX}{session}::{id}")
}

/// Build the synthetic tile key for one session's HUD banner.
pub fn hud_tile_key(session: &str) -> SessionKey {
    format!("{HUD_TILE_PREFIX}{session}")
}

/// Whether `key` identifies a synthetic annotation, HUD banner, or
/// `ReviewPause` HUD tile rather than an agent cursor tile.
pub fn is_annotation_or_hud_tile_key(key: &str) -> bool {
    key.starts_with(ANNOTATION_TILE_PREFIX)
        || key.starts_with(HUD_TILE_PREFIX)
        || crate::review_hud::is_review_hud_tile_key(key)
}

/// Whether a desktop rectangle `[x, y, width, height]` is finite with positive
/// area.
pub(crate) fn is_valid_rect(rect: [f64; 4]) -> bool {
    let [x, y, w, h] = rect;
    x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0
}

/// Outcome of resolving an [`cua_driver_contract::OverlayAnchor`] against a
/// live accessibility snapshot before passing geometry to `cursor-overlay`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnchorResolution {
    /// Normalized desktop rectangle `[x, y, width, height]` in screen units.
    Resolved([f64; 4]),
    /// The referenced `element_token` disappeared or yielded invalid geometry.
    Stale,
}

/// Normalized anchor passed from the live runtime into the overlay layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedAnchor {
    pub resolution: AnchorResolution,
}

impl ResolvedAnchor {
    /// Wrap a desktop rectangle, marking it [`AnchorResolution::Stale`] if any
    /// coordinate is non-finite or its width/height is non-positive.
    pub fn resolved(rect: [f64; 4]) -> Self {
        if is_valid_rect(rect) {
            Self {
                resolution: AnchorResolution::Resolved(rect),
            }
        } else {
            Self::stale()
        }
    }

    pub const fn stale() -> Self {
        Self {
            resolution: AnchorResolution::Stale,
        }
    }

    pub fn rect(&self) -> Option<[f64; 4]> {
        match self.resolution {
            AnchorResolution::Resolved(rect) if is_valid_rect(rect) => Some(rect),
            _ => None,
        }
    }
}

/// One resolved visual annotation ready to store and rasterize.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAnnotation {
    pub id: String,
    pub shape: OverlayShape,
    pub rect: [f64; 4],
    pub label: Option<String>,
    pub tone: OverlayTone,
    pub ttl: Duration,
    pub pin: Option<u64>,
}

/// One resolved HUD banner ready to store and rasterize.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedHudText {
    pub text: String,
    pub placement: OverlayHudPlacement,
    pub ttl: Duration,
    pub target_rect: Option<[f64; 4]>,
}

#[derive(Debug, Clone)]
struct ActiveAnnotation {
    id: String,
    shape: OverlayShape,
    rect: [f64; 4],
    label: Option<String>,
    tone: OverlayTone,
    pin: Option<u64>,
    expires_at: Instant,
}

#[derive(Debug, Clone)]
struct ActiveHud {
    text: String,
    placement: OverlayHudPlacement,
    target_rect: Option<[f64; 4]>,
    expires_at: Instant,
}

#[derive(Debug, Clone)]
struct SessionOverlayState {
    order: u64,
    annotations: Vec<ActiveAnnotation>,
    hud: Option<ActiveHud>,
}

impl SessionOverlayState {
    fn is_empty(&self) -> bool {
        self.annotations.is_empty() && self.hud.is_none()
    }
}

/// Snapshot of one active annotation copied out of the model for painting.
#[derive(Debug, Clone)]
pub(crate) struct AnnotationSprite {
    pub tile_key: SessionKey,
    pub shape: OverlayShape,
    pub rect: [f64; 4],
    pub label: Option<String>,
    pub tone: OverlayTone,
    pub pin: Option<u64>,
}

/// Snapshot of one active HUD banner copied out of the model for painting.
#[derive(Debug, Clone)]
pub(crate) struct HudSprite {
    pub tile_key: SessionKey,
    pub text: String,
    pub placement: OverlayHudPlacement,
    pub target_rect: Option<[f64; 4]>,
}

/// Per-session annotations (max [`MAX_OVERLAY_ANNOTATIONS`]) and HUD banners
/// (max 1 per session) with monotonic TTL expiry.
#[derive(Debug, Default)]
pub struct OverlayAnnotations {
    sessions: HashMap<SessionKey, SessionOverlayState>,
    created: u64,
}

impl OverlayAnnotations {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace `session`'s active annotations.
    ///
    /// Invalid rects (non-finite or non-positive area), empty ids, duplicate
    /// ids, and zero TTLs are ignored. At most [`MAX_OVERLAY_ANNOTATIONS`]
    /// items are kept, and labels are sanitized to [`MAX_OVERLAY_LABEL_CHARS`].
    pub fn set_annotations(
        &mut self,
        session: &str,
        items: Vec<ResolvedAnnotation>,
        now: Instant,
    ) -> bool {
        if session.is_empty() {
            return false;
        }
        let max_ttl = Duration::from_millis(u64::from(MAX_ANNOTATION_TTL_MS));
        let mut seen_ids = HashSet::new();
        let mut accepted = Vec::with_capacity(items.len().min(MAX_OVERLAY_ANNOTATIONS));

        for item in items {
            if accepted.len() >= MAX_OVERLAY_ANNOTATIONS {
                break;
            }
            let Some(clean_id) = sanitize_overlay_text(&item.id, MAX_OVERLAY_ANNOTATION_ID_CHARS)
            else {
                continue;
            };
            if !is_valid_rect(item.rect) || item.ttl.is_zero() {
                continue;
            }
            if !seen_ids.insert(clean_id.clone()) {
                continue;
            }
            let ttl = item.ttl.min(max_ttl);
            let Some(expires_at) = now.checked_add(ttl) else {
                continue;
            };
            let label = item
                .label
                .as_deref()
                .and_then(|text| sanitize_overlay_text(text, MAX_OVERLAY_LABEL_CHARS));
            accepted.push(ActiveAnnotation {
                id: clean_id,
                shape: item.shape,
                rect: item.rect,
                label,
                tone: item.tone,
                pin: item.pin,
                expires_at,
            });
        }

        if accepted.is_empty() {
            if let Some(entry) = self.sessions.get_mut(session) {
                let had = !entry.annotations.is_empty();
                entry.annotations.clear();
                if entry.is_empty() {
                    self.sessions.remove(session);
                }
                return had;
            }
            return false;
        }

        let created = &mut self.created;
        let entry = self
            .sessions
            .entry(session.to_owned())
            .or_insert_with(|| {
                *created += 1;
                SessionOverlayState {
                    order: *created,
                    annotations: Vec::new(),
                    hud: None,
                }
            });
        entry.annotations = accepted;
        true
    }

    /// Set or replace `session`'s click-through HUD banner.
    ///
    /// Text is sanitized and clamped to [`MAX_OVERLAY_HUD_TEXT_CHARS`]. An
    /// empty sanitized message or zero TTL clears any active HUD for `session`.
    pub fn set_hud_text(&mut self, session: &str, hud: ResolvedHudText, now: Instant) -> bool {
        if session.is_empty() {
            return false;
        }
        let clean_text = (!hud.ttl.is_zero())
            .then(|| sanitize_overlay_text(&hud.text, MAX_OVERLAY_HUD_TEXT_CHARS))
            .flatten();
        let Some(text) = clean_text else {
            if let Some(entry) = self.sessions.get_mut(session) {
                let had = entry.hud.take().is_some();
                if entry.is_empty() {
                    self.sessions.remove(session);
                }
                return had;
            }
            return false;
        };

        let max_ttl = Duration::from_millis(u64::from(MAX_HUD_TTL_MS));
        let ttl = hud.ttl.min(max_ttl);
        let Some(expires_at) = now.checked_add(ttl) else {
            return false;
        };
        let target_rect = hud.target_rect.filter(|rect| is_valid_rect(*rect));

        let created = &mut self.created;
        let entry = self
            .sessions
            .entry(session.to_owned())
            .or_insert_with(|| {
                *created += 1;
                SessionOverlayState {
                    order: *created,
                    annotations: Vec::new(),
                    hud: None,
                }
            });
        entry.hud = Some(ActiveHud {
            text,
            placement: hud.placement,
            target_rect,
            expires_at,
        });
        true
    }

    /// Clear every annotation and HUD banner owned by `session`.
    pub fn clear_session(&mut self, session: &str) -> bool {
        self.sessions.remove(session).is_some()
    }

    /// Remove all overlay state when a session ends.
    pub fn remove_session(&mut self, session: &str) -> bool {
        self.clear_session(session)
    }

    /// Drop every annotation and HUD whose TTL has elapsed at `now`.
    /// Returns `true` if at least one item was removed.
    pub fn prune_expired(&mut self, now: Instant) -> bool {
        let mut removed = false;
        self.sessions.retain(|_, state| {
            let before_len = state.annotations.len();
            state.annotations.retain(|ann| ann.expires_at > now);
            if state.annotations.len() != before_len {
                removed = true;
            }
            if state.hud.as_ref().is_some_and(|hud| hud.expires_at <= now) {
                state.hud = None;
                removed = true;
            }
            !state.is_empty()
        });
        removed
    }

    /// Shortest remaining duration until the next annotation or HUD expires.
    /// `None` when nothing is scheduled, letting the host thread park with
    /// zero timer overhead.
    pub fn next_expiry(&self, now: Instant) -> Option<Duration> {
        let mut earliest: Option<Instant> = None;
        for state in self.sessions.values() {
            for ann in &state.annotations {
                earliest = Some(earliest.map_or(ann.expires_at, |cur| cur.min(ann.expires_at)));
            }
            if let Some(hud) = &state.hud {
                earliest = Some(earliest.map_or(hud.expires_at, |cur| cur.min(hud.expires_at)));
            }
        }
        earliest.map(|at| at.saturating_duration_since(now))
    }

    pub fn active_annotation_count(&self, session: &str, now: Instant) -> usize {
        self.sessions.get(session).map_or(0, |state| {
            state
                .annotations
                .iter()
                .filter(|ann| ann.expires_at > now)
                .count()
        })
    }

    pub fn has_active_hud(&self, session: &str, now: Instant) -> bool {
        self.sessions
            .get(session)
            .and_then(|state| state.hud.as_ref())
            .is_some_and(|hud| hud.expires_at > now)
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    pub(crate) fn visible_annotations(&self, now: Instant) -> Vec<AnnotationSprite> {
        let mut ordered: Vec<(&SessionKey, &SessionOverlayState)> = self.sessions.iter().collect();
        ordered.sort_by_key(|(_, state)| state.order);

        let mut out = Vec::new();
        for (session, state) in ordered {
            for ann in &state.annotations {
                if ann.expires_at > now {
                    out.push(AnnotationSprite {
                        tile_key: annotation_tile_key(session, &ann.id),
                        shape: ann.shape,
                        rect: ann.rect,
                        label: ann.label.clone(),
                        tone: ann.tone,
                        pin: ann.pin,
                    });
                }
            }
        }
        out
    }

    pub(crate) fn visible_huds(&self, now: Instant) -> Vec<HudSprite> {
        let mut ordered: Vec<(&SessionKey, &SessionOverlayState)> = self.sessions.iter().collect();
        ordered.sort_by_key(|(_, state)| state.order);

        let mut out = Vec::new();
        for (session, state) in ordered {
            if let Some(hud) = &state.hud {
                if hud.expires_at > now {
                    out.push(HudSprite {
                        tile_key: hud_tile_key(session),
                        text: hud.text.clone(),
                        placement: hud.placement,
                        target_rect: hud.target_rect,
                    });
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DEFAULT_CURSOR_KEY;

    fn sample_annotation(id: &str, ttl: Duration) -> ResolvedAnnotation {
        ResolvedAnnotation {
            id: id.to_owned(),
            shape: OverlayShape::Box,
            rect: [100.0, 120.0, 80.0, 32.0],
            label: Some("Click Save".to_owned()),
            tone: OverlayTone::Focus,
            ttl,
            pin: None,
        }
    }

    fn sample_hud(text: &str, ttl: Duration) -> ResolvedHudText {
        ResolvedHudText {
            text: text.to_owned(),
            placement: OverlayHudPlacement::TopCenter,
            ttl,
            target_rect: None,
        }
    }

    #[test]
    fn crud_limits_and_deduplication_are_enforced() {
        let mut state = OverlayAnnotations::new();
        let now = Instant::now();

        let mut items = Vec::new();
        for idx in 0..20 {
            items.push(sample_annotation(&format!("ann-{idx}"), Duration::from_secs(4)));
        }
        assert!(state.set_annotations("s1", items, now));
        assert_eq!(
            state.active_annotation_count("s1", now),
            MAX_OVERLAY_ANNOTATIONS
        );
        assert!(!state.has_active_hud("s1", now));

        // Duplicate ids within one call are collapsed cleanly.
        assert!(state.set_annotations(
            "s1",
            vec![
                sample_annotation("dup", Duration::from_secs(2)),
                sample_annotation("dup", Duration::from_secs(2)),
            ],
            now,
        ));
        assert_eq!(state.active_annotation_count("s1", now), 1);

        assert!(state.set_hud_text("s1", sample_hud("Guide mode active", Duration::from_secs(5)), now));
        assert!(state.has_active_hud("s1", now));

        assert!(state.clear_session("s1"));
        assert!(!state.clear_session("s1"));
        assert!(state.is_empty());
        assert_eq!(state.active_annotation_count("s1", now), 0);
        assert!(!state.has_active_hud("s1", now));
    }

    #[test]
    fn invalid_rects_and_control_characters_are_sanitized_or_rejected() {
        let mut state = OverlayAnnotations::new();
        let now = Instant::now();

        let bad_rects = [
            [f64::NAN, 0.0, 50.0, 50.0],
            [0.0, f64::INFINITY, 50.0, 50.0],
            [10.0, 10.0, 0.0, 50.0],
            [10.0, 10.0, 50.0, -5.0],
        ];
        let mut items: Vec<ResolvedAnnotation> = bad_rects
            .into_iter()
            .enumerate()
            .map(|(i, rect)| ResolvedAnnotation {
                id: format!("bad-{i}"),
                shape: OverlayShape::Highlight,
                rect,
                label: None,
                tone: OverlayTone::Warning,
                ttl: Duration::from_secs(3),
                pin: None,
            })
            .collect();

        items.push(ResolvedAnnotation {
            id: "good".to_owned(),
            shape: OverlayShape::Arrow,
            rect: [20.0, 30.0, 100.0, 40.0],
            label: Some(format!("\x1b[31mDanger\x1b[0m\0 {}", "x".repeat(200))),
            tone: OverlayTone::Danger,
            ttl: Duration::from_secs(3),
            pin: Some(99),
        });

        assert!(state.set_annotations("s1", items, now));
        let visible = state.visible_annotations(now);
        assert_eq!(visible.len(), 1);
        let label = visible[0].label.as_deref().unwrap();
        assert!(!label.contains('\x1b'));
        assert!(!label.contains('\0'));
        assert!(label.starts_with("Danger "));
        assert_eq!(label.chars().count(), MAX_OVERLAY_LABEL_CHARS);
        assert!(label.ends_with('…'));

        let long_hud = format!("\x1b[1mStep 1:\x1b[0m\0 {}", "y".repeat(300));
        assert!(state.set_hud_text("s1", sample_hud(&long_hud, Duration::from_secs(5)), now));
        let huds = state.visible_huds(now);
        assert_eq!(huds.len(), 1);
        assert!(!huds[0].text.contains('\x1b'));
        assert!(!huds[0].text.contains('\0'));
        assert!(huds[0].text.starts_with("Step 1: "));
        assert_eq!(huds[0].text.chars().count(), MAX_OVERLAY_HUD_TEXT_CHARS);
        assert!(huds[0].text.ends_with('…'));

        // Anchor helper marks invalid geometry as Stale.
        assert_eq!(
            ResolvedAnchor::resolved([f64::NAN, 1.0, 10.0, 10.0]).resolution,
            AnchorResolution::Stale
        );
        assert_eq!(
            ResolvedAnchor::resolved([1.0, 2.0, 30.0, 40.0]).rect(),
            Some([1.0, 2.0, 30.0, 40.0])
        );
    }

    #[test]
    fn ttl_expiry_prunes_and_computes_exact_next_expiry() {
        let mut state = OverlayAnnotations::new();
        let t0 = Instant::now();

        state.set_annotations(
            "s1",
            vec![
                sample_annotation("short", Duration::from_millis(500)),
                sample_annotation("long", Duration::from_millis(2_000)),
            ],
            t0,
        );
        state.set_hud_text("s1", sample_hud("Banner", Duration::from_millis(1_200)), t0);

        assert_eq!(state.next_expiry(t0), Some(Duration::from_millis(500)));
        assert!(!state.prune_expired(t0 + Duration::from_millis(499)));

        // At 500 ms, "short" expires; next deadline is the 1200 ms HUD (700 ms left).
        let t1 = t0 + Duration::from_millis(500);
        assert!(state.prune_expired(t1));
        assert_eq!(state.active_annotation_count("s1", t1), 1);
        assert!(state.has_active_hud("s1", t1));
        assert_eq!(state.next_expiry(t1), Some(Duration::from_millis(700)));

        // At 1200 ms, HUD expires; next deadline is "long" (800 ms left).
        let t2 = t0 + Duration::from_millis(1_200);
        assert!(state.prune_expired(t2));
        assert!(!state.has_active_hud("s1", t2));
        assert_eq!(state.active_annotation_count("s1", t2), 1);
        assert_eq!(state.next_expiry(t2), Some(Duration::from_millis(800)));

        // At 2000 ms, everything is gone and next_expiry is None.
        let t3 = t0 + Duration::from_millis(2_000);
        assert!(state.prune_expired(t3));
        assert!(state.is_empty());
        assert_eq!(state.next_expiry(t3), None);
    }

    #[test]
    fn remove_session_isolates_sessions_and_tile_keys_never_collide_with_default_cursor() {
        let mut state = OverlayAnnotations::new();
        let now = Instant::now();
        state.set_annotations("s1", vec![sample_annotation("a", Duration::from_secs(4))], now);
        state.set_annotations("s2", vec![sample_annotation("b", Duration::from_secs(4))], now);
        state.set_hud_text("s2", sample_hud("Keep me", Duration::from_secs(4)), now);

        assert!(state.remove_session("s1"));
        assert_eq!(state.active_annotation_count("s1", now), 0);
        assert_eq!(state.active_annotation_count("s2", now), 1);
        assert!(state.has_active_hud("s2", now));

        let ann_key = annotation_tile_key(DEFAULT_CURSOR_KEY, "box-1");
        let hud_key = hud_tile_key(DEFAULT_CURSOR_KEY);
        assert_ne!(ann_key, DEFAULT_CURSOR_KEY);
        assert_ne!(hud_key, DEFAULT_CURSOR_KEY);
        assert_ne!(ann_key, hud_key);
        assert!(is_annotation_or_hud_tile_key(&ann_key));
        assert!(is_annotation_or_hud_tile_key(&hud_key));
        assert!(!is_annotation_or_hud_tile_key(DEFAULT_CURSOR_KEY));
    }
}
