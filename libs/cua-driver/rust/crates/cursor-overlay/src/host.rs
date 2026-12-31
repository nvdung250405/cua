// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Layer 3: the process's one overlay.
//!
//! Tools change the cursors in place and wake the host thread, so a command
//! never waits for a frame and the next read already sees it. The thread
//! animates while something moves and then parks in `recv()`: a resting
//! overlay has no timer except one deadline for the idle fade.
//!
//! Each OS supplies an [`OverlaySurface`]. It is opened when the first cursor
//! is shown or a tool asks whether the overlay works, so starting the driver
//! never waits for a display.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use cua_driver_contract::OverlayHudPlacement;
use cua_driver_core::agent_cursor::{
    overlay_suppressed, OverlayHostState, OverlayHostTracker, OverlayUnavailableReason,
    DEFAULT_OVERLAY_STARTUP_TIMEOUT,
};
use cua_driver_core::cursor_events::{install_cursor_event_sink, CursorEvent};
use cua_driver_core::session;
use cua_driver_core::user_takeover::{
    set_active_review_hud_geometry, AtomicReviewHudGeometry, HudBounds, ReviewHudGeometry,
};

use crate::annotations::{
    is_valid_rect, AnnotationSprite, HudSprite, OverlayAnnotations, ResolvedAnnotation,
    ResolvedHudText,
};
use crate::raster::{
    rasterize, rasterize_annotation, rasterize_hud_text, rasterize_review_hud, sane_scale,
    session_fill, tone_rgb, AnnotationLook, HudTextLook, Look, Pose, Raster, ReviewHudLook, Tile,
};
use crate::review_hud::{ReviewHudRequest, ReviewHudSprite, ReviewPauseHud};
use crate::settings::{self, BadgeMode};
use crate::state::{Activity, CursorState, Cursors};
use crate::{CursorConfig, OverlayCommand, SessionKey};

const FRAME: Duration = Duration::from_micros(16_667);
/// Other apps raise windows at any time. Under commands that arrive faster than
/// this a surface leaves its windows where they are in the stack.
pub const RESTACK_EVERY: Duration = Duration::from_millis(100);
/// A window can open or come up over the cursor just after the action that moved
/// it, and a surface may have skipped the last restack. Present this often after
/// the last command, each late enough to restack, then park.
const RESTACKS: u8 = 3;
const RESTACK_AFTER: Duration = RESTACK_EVERY.saturating_mul(2);
/// How stale the display layout may be when a command arrives.
const RESYNC_AFTER: Duration = Duration::from_millis(500);

/// One monitor, from the platform's existing display layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Display {
    /// Bounds in the platform's screen units, the units of cursor positions.
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    /// Device pixels per logical point: how large the artwork is drawn.
    pub scale: f64,
    /// Device pixels per screen unit. It equals `scale` where the platform
    /// counts in points, and is 1 where it counts in pixels.
    pub pixels_per_unit: f64,
}

impl Display {
    fn distance(&self, (x, y): (f64, f64)) -> f64 {
        let outside =
            |at: f64, start: f64, size: f64| (start - at).max(at - (start + size)).max(0.0);
        // Half-open, so a point on a seam belongs to the display it enters.
        let seam = |at: f64, end: f64| if at >= end { f64::MIN_POSITIVE } else { 0.0 };
        outside(x, self.x, self.width).hypot(outside(y, self.y, self.height))
            + seam(x, self.x + self.width)
            + seam(y, self.y + self.height)
    }

    /// Whether any of `tile` is on this display.
    pub fn shows(&self, tile: &Tile) -> bool {
        let (width, height) = (
            f64::from(tile.width) / tile.scale,
            f64::from(tile.height) / tile.scale,
        );
        tile.x < self.x + self.width
            && tile.y < self.y + self.height
            && tile.x + width > self.x
            && tile.y + height > self.y
    }
}

/// The surface lost its display connection.
#[derive(Debug)]
pub struct SurfaceLost(pub String);

/// What an OS has to provide. Every window it creates is click-through, never
/// takes focus and never appears in a window list. All calls come from the
/// host thread.
pub trait OverlaySurface {
    /// The displays as they are now.
    fn sync_displays(&mut self) -> Result<Vec<Display>, SurfaceLost>;

    /// Show exactly these cursors, bottom first, above their pinned windows.
    /// A surface that shares one window between cursors follows the last one.
    /// An empty list leaves nothing on screen once it returns.
    /// Tiles whose `serial` was already presented only move.
    fn present(&mut self, tiles: &[Tile]) -> Result<(), SurfaceLost>;

    /// Native ids of the windows this surface owns now, for capture filters,
    /// window lists and focus guards to leave out.
    fn excluded_window_ids(&self) -> Vec<u64>;
}

/// A surface that shows nothing, for tests that need a working overlay.
#[doc(hidden)]
pub struct Blank;

impl Blank {
    pub fn open() -> Opened {
        Ok(Box::new(Self))
    }
}

impl OverlaySurface for Blank {
    fn sync_displays(&mut self) -> Result<Vec<Display>, SurfaceLost> {
        Ok(Vec::new())
    }

    fn present(&mut self, _: &[Tile]) -> Result<(), SurfaceLost> {
        Ok(())
    }

    fn excluded_window_ids(&self) -> Vec<u64> {
        Vec::new()
    }
}

pub type Opened = Result<Box<dyn OverlaySurface>, OverlayUnavailableReason>;

enum Control {
    /// The cursors changed.
    Wake,
    /// Open the surface now, so a tool can report whether it works.
    Open,
    /// Take every cursor off the screen until `Reveal`.
    Conceal(Sender<Result<Vec<Tile>, String>>),
    Reveal,
}

struct Model {
    config: CursorConfig,
    cursors: Cursors,
    annotations: OverlayAnnotations,
    review_hud: ReviewPauseHud,
    /// The time the cursors were last stepped to.
    at: Instant,
}

impl Model {
    fn step(&mut self) -> Activity {
        let now = Instant::now();
        let elapsed = now.saturating_duration_since(self.at);
        self.at = now;
        self.cursors.step(elapsed.as_secs_f64())
    }
}

/// Lock-free reader / serialized writer snapshot of one optional desktop rect
/// `[x, y, width, height]`.
///
/// Readers (`load`) use pure atomics and never touch any mutex, so low-level
/// OS input hooks can check HUD hit bounds in sub-microsecond time without
/// lock contention.
struct AtomicRectSlot {
    /// Even = consistent snapshot, odd = write in progress.
    seq: AtomicU64,
    active: AtomicBool,
    bits: [AtomicU64; 4],
    writer: Mutex<()>,
}

impl AtomicRectSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            active: AtomicBool::new(false),
            bits: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            writer: Mutex::new(()),
        }
    }

    fn store(&self, rect: Option<[f64; 4]>) {
        let _guard = lock(&self.writer);
        let valid = rect.filter(|r| is_valid_rect(*r));
        self.seq.fetch_add(1, Ordering::AcqRel);
        if let Some([x, y, w, h]) = valid {
            self.bits[0].store(x.to_bits(), Ordering::Relaxed);
            self.bits[1].store(y.to_bits(), Ordering::Relaxed);
            self.bits[2].store(w.to_bits(), Ordering::Relaxed);
            self.bits[3].store(h.to_bits(), Ordering::Relaxed);
            self.active.store(true, Ordering::Relaxed);
        } else {
            self.active.store(false, Ordering::Relaxed);
        }
        self.seq.fetch_add(1, Ordering::Release);
    }

    fn load(&self) -> Option<[f64; 4]> {
        for _ in 0..8 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let active = self.active.load(Ordering::Relaxed);
            let rect = if active {
                Some([
                    f64::from_bits(self.bits[0].load(Ordering::Relaxed)),
                    f64::from_bits(self.bits[1].load(Ordering::Relaxed)),
                    f64::from_bits(self.bits[2].load(Ordering::Relaxed)),
                    f64::from_bits(self.bits[3].load(Ordering::Relaxed)),
                ])
            } else {
                None
            };
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return rect;
            }
            std::hint::spin_loop();
        }
        None
    }
}

/// The overlay of this process. Tools use it from any thread.
pub struct OverlayHost {
    model: Mutex<Option<Model>>,
    control: OnceLock<Sender<Control>>,
    /// A tool asked for the surface, maybe before there was a thread to ask.
    open_requested: AtomicBool,
    waking: AtomicBool,
    /// The display layout is out of date.
    moved_displays: AtomicBool,
    state: OverlayHostTracker,
    windows: Mutex<Vec<u64>>,
    shown: AtomicBool,
    frames: AtomicU64,
    /// Bounds of the active HUD banner painted by `HostThread`.
    hud_banner_rect: AtomicRectSlot,
    /// Bounds of an active `ReviewPause` HUD (takes precedence over `hud_banner_rect`).
    review_hud_rect: AtomicRectSlot,
    /// Full button-aware geometry of the active `ReviewPause` HUD (`hud` + Confirm/Reject).
    review_hud_geometry: AtomicReviewHudGeometry,
    /// The host thread waits with no frame due.
    #[cfg(test)]
    parked: AtomicBool,
}

pub static OVERLAY: OverlayHost = OverlayHost::new();

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether `key` may draw a cursor. The viewer of a human-origin session is
/// the one pointing, so an agent cursor there would only shadow them.
pub fn draws_cursor(key: &str) -> bool {
    !key.is_empty() && !overlay_suppressed(key)
}

/// Why `key`'s cursor cannot be turned on or off, if it cannot.
fn controllable(key: &str) -> Result<(), OverlayUnavailableReason> {
    if key.is_empty() {
        Err(OverlayUnavailableReason::NotEnabledByHost)
    } else if overlay_suppressed(key) {
        Err(OverlayUnavailableReason::SuppressedForSession)
    } else {
        Ok(())
    }
}

impl OverlayHost {
    pub const fn new() -> Self {
        Self {
            model: Mutex::new(None),
            control: OnceLock::new(),
            open_requested: AtomicBool::new(false),
            waking: AtomicBool::new(false),
            moved_displays: AtomicBool::new(false),
            state: OverlayHostTracker::new(),
            windows: Mutex::new(Vec::new()),
            shown: AtomicBool::new(false),
            frames: AtomicU64::new(0),
            hud_banner_rect: AtomicRectSlot::new(),
            review_hud_rect: AtomicRectSlot::new(),
            review_hud_geometry: AtomicReviewHudGeometry::new(),
            #[cfg(test)]
            parked: AtomicBool::new(false),
        }
    }

    /// Accept commands from now on. Drawing begins with [`Self::start`].
    pub fn init(&'static self, config: CursorConfig) {
        let mut model = lock(&self.model);
        if model.is_none() {
            *model = Some(Model {
                cursors: Cursors::new(config.reduced_motion, config.idle_hide_ms),
                annotations: OverlayAnnotations::new(),
                review_hud: ReviewPauseHud::new(),
                config,
                at: Instant::now(),
            });
        }
        drop(model);
        install_cursor_event_sink(Arc::new(move |event| self.on_event(event)));
    }

    /// Run the host thread, unless the overlay is off or already runs.
    pub fn start(&'static self, open: impl FnMut() -> Opened + Send + 'static) {
        if !self.configured() {
            self.unavailable(OverlayUnavailableReason::NotEnabledByHost);
            return;
        }
        let (control, wakes) = channel();
        if self.control.set(control).is_err() {
            return;
        }
        let thread = std::thread::Builder::new().name("cua-overlay".into());
        let spawned = thread.spawn(move || {
            let reason = HostThread::new(self, Box::new(open)).run(&wakes);
            self.unavailable(reason);
        });
        if let Err(error) = spawned {
            tracing::error!("cannot start the cursor overlay: {error}");
            self.unavailable(OverlayUnavailableReason::SpawnFailed);
        }
        // Commands may have come before there was a thread to wake.
        self.wake();
        // So may a readiness check. The swaps here and in `ensure_ready` are
        // ordered, so at least one side sees the other; a second `Open` does
        // nothing.
        if self.open_requested.swap(false, Ordering::AcqRel) {
            self.request_open();
        }
    }

    /// Whether this process was started with an overlay.
    pub fn configured(&self) -> bool {
        lock(&self.model).as_ref().is_some_and(|m| m.config.enabled)
    }

    fn sync_global_review_geometry(&self, geometry: Option<ReviewHudGeometry>) {
        if std::ptr::eq(self, &OVERLAY) {
            set_active_review_hud_geometry(geometry);
        }
    }

    /// Report the overlay as gone. The first reason wins.
    pub fn unavailable(&self, reason: OverlayUnavailableReason) {
        self.state.mark_unavailable(reason);
        self.shown.store(false, Ordering::Release);
        self.hud_banner_rect.store(None);
        self.review_hud_rect.store(None);
        self.review_hud_geometry.store(None);
        self.sync_global_review_geometry(None);
        lock(&self.windows).clear();
    }

    fn request_open(&self) {
        if let Some(control) = self.control.get() {
            let _ = control.send(Control::Open);
        }
    }

    /// Whether the overlay can draw, opening its surface if nothing did yet.
    /// The host may still be on its way to [`Self::start`], as on macOS where
    /// the main thread launches AppKit first, so this waits for it.
    pub async fn ensure_ready(&'static self) -> Result<(), OverlayUnavailableReason> {
        if self.state.state() == OverlayHostState::NotStarted && self.configured() {
            self.state.mark_starting();
            self.open_requested.swap(true, Ordering::AcqRel);
            self.request_open();
        }
        self.state
            .wait_ready_async(DEFAULT_OVERLAY_STARTUP_TIMEOUT)
            .await
    }

    /// Change `key`'s cursor. Returns whether an overlay took the command.
    pub fn send(&self, key: &str, command: OverlayCommand) -> bool {
        let stopped = matches!(self.state.state(), OverlayHostState::Unavailable(_));
        // Input queued before its session ended must not bring the cursor back.
        if stopped || !draws_cursor(key) || session::is_session_ended(key) {
            return false;
        }
        {
            let mut model = lock(&self.model);
            let Some(model) = model.as_mut().filter(|model| model.config.enabled) else {
                return false;
            };
            // Bring the clock up to now, so a new glide starts at its start.
            model.step();
            model.cursors.apply(key, command);
        }
        self.wake();
        true
    }

    /// Turn `key`'s cursor on or off once a working overlay is certain.
    pub async fn set_enabled(
        &'static self,
        key: &str,
        enabled: bool,
    ) -> Result<(), OverlayUnavailableReason> {
        controllable(key)?;
        self.ensure_ready().await?;
        self.send(key, OverlayCommand::SetEnabled(enabled))
            .then_some(())
            .ok_or(OverlayUnavailableReason::RendererStopped)
    }

    /// Drop an ended session's cursor, annotations, HUD, and `ReviewPause` card,
    /// and nobody else's.
    pub fn remove(&self, key: &str) {
        let removed = lock(&self.model).as_mut().is_some_and(|model| {
            let cursor_removed = model.cursors.remove(key);
            let overlay_removed = model.annotations.remove_session(key);
            let review_removed = model.review_hud.clear(Some(key));
            cursor_removed || overlay_removed || review_removed
        });
        if removed {
            self.wake();
        }
    }

    /// Show or replace the `ReviewPause` confirmation HUD card for `session`.
    pub fn show_review_hud(&self, session: &str, request: ReviewHudRequest) -> bool {
        let stopped = matches!(self.state.state(), OverlayHostState::Unavailable(_));
        if stopped || session.is_empty() || session::is_session_ended(session) {
            return false;
        }
        let accepted = {
            let mut model = lock(&self.model);
            let Some(model) = model.as_mut().filter(|model| model.config.enabled) else {
                return false;
            };
            model.review_hud.show(session, request, Instant::now())
        };
        if accepted {
            self.wake();
        }
        accepted
    }

    /// Clear the active `ReviewPause` HUD card (for `session` when `Some`, or
    /// unconditionally when `None`).
    pub fn clear_review_hud(&self, session: Option<&str>) {
        let removed = lock(&self.model)
            .as_mut()
            .is_some_and(|model| model.review_hud.clear(session));
        if removed {
            self.wake();
        }
    }

    /// True when a non-expired `ReviewPause` HUD card is active.
    pub fn has_active_review_hud(&self) -> bool {
        let now = Instant::now();
        lock(&self.model)
            .as_ref()
            .is_some_and(|model| model.review_hud.is_active(now))
    }

    /// Lock-free desktop geometry (`hud`, `confirm_button`, `reject_button`) of
    /// the active `ReviewPause` HUD card.
    pub fn active_review_hud_geometry(&self) -> Option<ReviewHudGeometry> {
        self.review_hud_geometry.load()
    }

    /// Replace `session`'s active visual annotations. Returns whether the
    /// overlay accepted the update.
    pub fn set_annotations(&self, session: &str, items: Vec<ResolvedAnnotation>) -> bool {
        let stopped = matches!(self.state.state(), OverlayHostState::Unavailable(_));
        if stopped || session.is_empty() || session::is_session_ended(session) {
            return false;
        }
        {
            let mut model = lock(&self.model);
            let Some(model) = model.as_mut().filter(|model| model.config.enabled) else {
                return false;
            };
            model
                .annotations
                .set_annotations(session, items, Instant::now());
        }
        self.wake();
        true
    }

    /// Show or replace `session`'s click-through HUD banner. Returns whether
    /// the overlay accepted the update.
    pub fn set_hud_text(&self, session: &str, hud: ResolvedHudText) -> bool {
        let stopped = matches!(self.state.state(), OverlayHostState::Unavailable(_));
        if stopped || session.is_empty() || session::is_session_ended(session) {
            return false;
        }
        {
            let mut model = lock(&self.model);
            let Some(model) = model.as_mut().filter(|model| model.config.enabled) else {
                return false;
            };
            model
                .annotations
                .set_hud_text(session, hud, Instant::now());
        }
        self.wake();
        true
    }

    /// Clear all annotations and any HUD banner owned by `session`.
    pub fn clear_annotations(&self, session: &str) {
        let removed = lock(&self.model)
            .as_mut()
            .is_some_and(|model| model.annotations.clear_session(session));
        if removed {
            self.wake();
        }
    }

    /// Number of active annotations and whether a HUD banner is currently
    /// active for `session`.
    pub fn annotation_counts(&self, session: &str) -> (usize, bool) {
        let now = Instant::now();
        lock(&self.model).as_ref().map_or((0, false), |model| {
            (
                model.annotations.active_annotation_count(session, now),
                model.annotations.has_active_hud(session, now),
            )
        })
    }

    /// Lock-free desktop bounds `[x, y, width, height]` of the active HUD
    /// window (`ReviewPause` HUD takes priority over the `hud_text` banner).
    ///
    /// Safe to call directly from low-level OS input hooks (`WP-1.3`).
    pub fn active_hud_rect(&self) -> Option<[f64; 4]> {
        self.review_hud_geometry
            .load()
            .map(|g| [g.hud.x, g.hud.y, g.hud.width, g.hud.height])
            .or_else(|| self.review_hud_rect.load())
            .or_else(|| self.hud_banner_rect.load())
    }

    /// Publish or clear the desktop bounds of the `ReviewPause` confirmation
    /// HUD so HUD-Aware Arbitration can exempt clicks inside it without
    /// acquiring any lock on the input-hook hot path.
    pub fn set_review_hud_rect(&self, rect: Option<[f64; 4]>) {
        self.review_hud_rect.store(rect);
    }

    /// Repaint and restack now, such as after another window was raised.
    pub fn wake(&self) {
        let Some(control) = self.control.get() else {
            return;
        };
        if !self.waking.swap(true, Ordering::AcqRel) {
            let _ = control.send(Control::Wake);
        }
    }

    /// Read the display layout again, however new the last one is.
    pub fn displays_changed(&self) {
        self.moved_displays.store(true, Ordering::Release);
        self.wake();
    }

    fn read<T>(&self, key: &str, read: impl FnOnce(&CursorState) -> T) -> Option<T> {
        lock(&self.model).as_ref()?.cursors.get(key).map(read)
    }

    /// Whether `key`'s cursor is on. A session without one yet follows the
    /// process's setting.
    pub fn is_enabled(&self, key: &str) -> bool {
        self.read(key, |cursor| cursor.enabled)
            .unwrap_or_else(|| self.configured())
    }

    /// Whether `key`'s label may show under its cursor.
    pub fn shows_label(&self, key: &str) -> bool {
        self.read(key, |cursor| cursor.show_label).unwrap_or(true)
    }

    /// Where `key`'s hotspot is now, including during a glide.
    pub fn position(&self, key: &str) -> Option<(f64, f64)> {
        self.read(key, CursorState::position).flatten()
    }

    /// Where `key`'s hotspot comes to rest.
    pub fn resting_position(&self, key: &str) -> Option<(f64, f64)> {
        self.read(key, CursorState::target).flatten()
    }

    /// Whether `key`'s cursor is on screen.
    pub fn is_visible(&self, key: &str) -> bool {
        lock(&self.model)
            .as_ref()
            .is_some_and(|m| m.cursors.visible().iter().any(|(k, ..)| *k == key))
    }

    /// Native ids of the overlay's own windows. Captures, window lists and
    /// focus guards leave these out.
    pub fn excluded_window_ids(&self) -> Vec<u64> {
        lock(&self.windows).clone()
    }

    pub fn owns_window(&self, id: u64) -> bool {
        lock(&self.windows).contains(&id)
    }

    /// Whether a screen capture taken now could contain overlay pixels.
    pub fn may_show_pixels(&self) -> bool {
        self.shown.load(Ordering::Acquire)
    }

    /// Frames given to the surface so far.
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Acquire)
    }

    /// Take every cursor off the screen for one capture and paint nothing until
    /// the result is dropped. `Err` says why pixels may still be there.
    pub fn conceal(&'static self, timeout: Duration) -> Result<Concealed, String> {
        let mut concealed = Concealed {
            host: self,
            tiles: Vec::new(),
        };
        let (reply, answer) = channel();
        let sent = self.control.get().map(|c| c.send(Control::Conceal(reply)));
        if !matches!(sent, Some(Ok(()))) {
            return Ok(concealed);
        }
        match answer.recv_timeout(timeout) {
            Ok(Ok(tiles)) => {
                concealed.tiles = tiles;
                Ok(concealed)
            }
            Ok(Err(error)) => Err(error),
            Err(_) => Err(format!(
                "the agent cursor overlay did not hide within {} ms",
                timeout.as_millis()
            )),
        }
    }

    fn on_event(&self, event: CursorEvent) {
        let (session, command) = match event {
            CursorEvent::SetSessionLabel { session, label } => {
                (session, OverlayCommand::SetSessionLabel(label))
            }
            CursorEvent::SetSessionLabelVisible { session, visible } => {
                (session, OverlayCommand::SetSessionLabelVisible(visible))
            }
            CursorEvent::Action { session } => (session, OverlayCommand::Touch),
        };
        self.send(&session, command);
    }
}

impl Default for OverlayHost {
    fn default() -> Self {
        Self::new()
    }
}

/// The overlay is off the screen while this lives.
pub struct Concealed {
    host: &'static OverlayHost,
    /// What was on screen before.
    pub tiles: Vec<Tile>,
}

impl Drop for Concealed {
    fn drop(&mut self) {
        if let Some(control) = self.host.control.get() {
            let _ = control.send(Control::Reveal);
        }
    }
}

/// A cursor's last raster, reused while its look stays the same.
struct Cached {
    look: Look,
    raster: Raster,
    pixels: Arc<Vec<u8>>,
    serial: u64,
}

/// An annotation's last raster, reused while its look stays the same.
struct AnnotationCached {
    look: AnnotationLook,
    raster: Raster,
    pixels: Arc<Vec<u8>>,
    serial: u64,
}

/// A HUD banner's last raster, reused while its look stays the same.
struct HudCached {
    look: HudTextLook,
    raster: Raster,
    pixels: Arc<Vec<u8>>,
    serial: u64,
}

/// The `ReviewPause` HUD's last raster, reused while its look (including the
/// whole-second countdown) stays unchanged.
struct ReviewHudCached {
    look: ReviewHudLook,
    raster: Raster,
    confirm_rect_logical: [f64; 4],
    reject_rect_logical: [f64; 4],
    pixels: Arc<Vec<u8>>,
    serial: u64,
}

/// Tiles and published HUD geometry produced for a single overlay frame.
#[derive(Default)]
struct BuiltFrame {
    tiles: Vec<Tile>,
    hud_rect: Option<[f64; 4]>,
    review_geometry: Option<ReviewHudGeometry>,
}

/// What to draw for one session, copied out of the model.
struct Sprite {
    session: SessionKey,
    at: (f64, f64),
    pin: Option<u64>,
    pose: Pose,
    ripple: Option<f64>,
    pressed: bool,
    alpha: f64,
}

struct HostThread {
    host: &'static OverlayHost,
    open: Box<dyn FnMut() -> Opened>,
    surface: Option<Box<dyn OverlaySurface>>,
    displays: Vec<Display>,
    cache: HashMap<SessionKey, Cached>,
    ann_cache: HashMap<SessionKey, AnnotationCached>,
    hud_cache: HashMap<SessionKey, HudCached>,
    review_cache: Option<ReviewHudCached>,
    review_hud_active: bool,
    serial: u64,
    shown: Vec<Tile>,
    concealed: bool,
    /// A command arrived since the last painted frame.
    commanded: bool,
    restacks: u8,
    painted: Option<Instant>,
    synced: Option<Instant>,
}

impl HostThread {
    fn new(host: &'static OverlayHost, open: Box<dyn FnMut() -> Opened>) -> Self {
        Self {
            host,
            open,
            surface: None,
            displays: Vec::new(),
            cache: HashMap::new(),
            ann_cache: HashMap::new(),
            hud_cache: HashMap::new(),
            review_cache: None,
            review_hud_active: false,
            serial: 0,
            shown: Vec::new(),
            concealed: false,
            commanded: false,
            restacks: 0,
            painted: None,
            synced: None,
        }
    }

    /// Returns why the overlay stopped.
    fn run(mut self, wakes: &Receiver<Control>) -> OverlayUnavailableReason {
        let mut timer = None;
        loop {
            #[cfg(test)]
            self.host
                .parked
                .store(timer.is_none_or(|due| due > FRAME), Ordering::Release);
            let first = match timer {
                None => wakes.recv().map_err(|_| RecvTimeoutError::Disconnected),
                Some(timer) => wakes.recv_timeout(timer),
            };
            if matches!(first, Err(RecvTimeoutError::Disconnected)) {
                return OverlayUnavailableReason::RendererStopped;
            }
            #[cfg(test)]
            self.host.parked.store(false, Ordering::Release);
            let taken = first
                .into_iter()
                .chain(wakes.try_iter())
                .try_for_each(|control| self.on_control(control));
            // Cleared after the queue is empty: a wake taken from it with the
            // flag still set would silence every later one. Cleared before
            // the cursors are read, so no change is missed.
            self.host.waking.store(false, Ordering::Release);
            match taken.and_then(|()| self.frame()) {
                Ok(next) => timer = next,
                Err(reason) => return reason,
            }
        }
    }

    fn on_control(&mut self, control: Control) -> Result<(), OverlayUnavailableReason> {
        self.commanded = true;
        match control {
            Control::Wake => {}
            Control::Open => {
                self.surface()?;
            }
            Control::Conceal(reply) => {
                self.concealed = true;
                self.host.hud_banner_rect.store(None);
                self.host.review_hud_geometry.store(None);
                if self.review_hud_active {
                    self.host.review_hud_rect.store(None);
                    self.review_hud_active = false;
                }
                self.host.sync_global_review_geometry(None);
                let shown = self.shown.clone();
                let hidden = self.present(Vec::new());
                let _ = reply.send(match hidden {
                    Ok(()) => Ok(shown),
                    Err(reason) => Err(format!("the overlay stopped: {}", reason.as_str())),
                });
                hidden?;
            }
            Control::Reveal => self.concealed = false,
        }
        Ok(())
    }

    fn surface(&mut self) -> Result<&mut Box<dyn OverlaySurface>, OverlayUnavailableReason> {
        if self.surface.is_none() {
            self.host.state.mark_starting();
            self.surface = Some((self.open)()?);
            self.displays.clear();
            self.host.state.mark_running();
        }
        self.surface
            .as_mut()
            .ok_or(OverlayUnavailableReason::InitializationFailed)
    }

    /// Paint one frame and say when the next is due. `None` parks the host.
    fn frame(&mut self) -> Result<Option<Duration>, OverlayUnavailableReason> {
        let started = Instant::now();
        if self.concealed {
            return Ok(None);
        }
        // Commands can arrive faster than frames, as in a drag.
        if let Some(due) = self
            .painted
            .map(|at| at + FRAME)
            .filter(|due| *due > started)
        {
            return Ok(Some(due - started));
        }
        let (
            activity,
            next_fade,
            next_expiry,
            next_review_tick,
            sprites,
            ann_sprites,
            hud_sprites,
            review_sprite,
        ) = {
            let mut model = lock(&self.host.model);
            let Some(model) = model.as_mut() else {
                return Ok(None);
            };
            let activity = model.step();
            let _pruned = model.annotations.prune_expired(started);
            let _review_pruned = model.review_hud.prune_expired(started);
            let next_fade = model.cursors.next_fade();
            let next_expiry = model.annotations.next_expiry(started);
            let next_review_tick = model.review_hud.next_tick(started);
            let sprites = sprites(&model.cursors);
            let ann_sprites = model.annotations.visible_annotations(started);
            let hud_sprites = model.annotations.visible_huds(started);
            let review_sprite = model.review_hud.visible(started);
            (
                activity,
                next_fade,
                next_expiry,
                next_review_tick,
                sprites,
                ann_sprites,
                hud_sprites,
                review_sprite,
            )
        };
        if std::mem::take(&mut self.commanded) {
            self.restacks = RESTACKS;
            let moved = self.host.moved_displays.swap(false, Ordering::AcqRel);
            if moved || self.synced.is_none_or(|at| at.elapsed() > RESYNC_AFTER) {
                self.displays.clear();
            }
        }
        let has_content = !sprites.is_empty()
            || !ann_sprites.is_empty()
            || !hud_sprites.is_empty()
            || review_sprite.is_some();
        let built = if !has_content {
            self.ann_cache.clear();
            self.hud_cache.clear();
            self.review_cache = None;
            BuiltFrame::default()
        } else {
            self.build_tiles(sprites, ann_sprites, hud_sprites, review_sprite)?
        };
        let BuiltFrame {
            tiles,
            hud_rect,
            review_geometry,
        } = built;
        self.host.hud_banner_rect.store(hud_rect);
        if let Some(geometry) = review_geometry {
            self.host.review_hud_geometry.store(Some(geometry));
            self.host.review_hud_rect.store(Some([
                geometry.hud.x,
                geometry.hud.y,
                geometry.hud.width,
                geometry.hud.height,
            ]));
            self.host.sync_global_review_geometry(Some(geometry));
            self.review_hud_active = true;
        } else if self.review_hud_active {
            self.host.review_hud_geometry.store(None);
            self.host.review_hud_rect.store(None);
            self.host.sync_global_review_geometry(None);
            self.review_hud_active = false;
        }
        let showing = !tiles.is_empty();
        self.present(tiles)?;
        self.painted = Some(started);

        if activity == Activity::Animating {
            return Ok(Some(FRAME.saturating_sub(started.elapsed())));
        }
        let elapsed = started.elapsed();
        let fade = next_fade.map(Duration::from_secs_f64);
        let expiry = next_expiry.map(|d| d.saturating_sub(elapsed));
        let review_tick = next_review_tick.map(|d| d.saturating_sub(elapsed));
        let next_deadline = [fade, expiry, review_tick].into_iter().flatten().min();
        if showing && self.restacks > 0 {
            self.restacks -= 1;
            return Ok(Some(
                next_deadline.map_or(RESTACK_AFTER, |at| at.min(RESTACK_AFTER)),
            ));
        }
        Ok(next_deadline)
    }

    /// Give the surface a frame, reopening a lost one once.
    fn present(&mut self, tiles: Vec<Tile>) -> Result<(), OverlayUnavailableReason> {
        if tiles.is_empty() && self.shown.is_empty() {
            return Ok(());
        }
        if let Err(SurfaceLost(error)) = self.surface()?.present(&tiles) {
            tracing::warn!("cursor overlay surface lost: {error}");
            self.surface = None;
            self.surface()?
                .present(&tiles)
                .map_err(|SurfaceLost(error)| {
                    tracing::error!("cursor overlay stopped: {error}");
                    OverlayUnavailableReason::RendererStopped
                })?;
        }
        let windows = self.surface()?.excluded_window_ids();
        *lock(&self.host.windows) = windows;
        self.host.shown.store(!tiles.is_empty(), Ordering::Release);
        self.host.frames.fetch_add(1, Ordering::AcqRel);
        self.shown = tiles;
        Ok(())
    }

    fn sync_displays_if_needed(&mut self) -> Result<(), OverlayUnavailableReason> {
        if self.displays.is_empty() {
            self.synced = Some(Instant::now());
            self.displays = match self.surface()?.sync_displays() {
                Ok(displays) => displays,
                Err(SurfaceLost(error)) => {
                    tracing::warn!("cursor overlay display query failed: {error}");
                    self.surface = None;
                    self.surface()?
                        .sync_displays()
                        .map_err(|_| OverlayUnavailableReason::NoDisplay)?
                }
            };
        }
        Ok(())
    }

    fn build_tiles(
        &mut self,
        sprites: Vec<Sprite>,
        ann_sprites: Vec<AnnotationSprite>,
        hud_sprites: Vec<HudSprite>,
        review_sprite: Option<ReviewHudSprite>,
    ) -> Result<BuiltFrame, OverlayUnavailableReason> {
        self.sync_displays_if_needed()?;
        let mut tiles = Vec::with_capacity(
            sprites.len()
                + ann_sprites.len()
                + hud_sprites.len()
                + usize::from(review_sprite.is_some()),
        );

        if !sprites.is_empty() {
            let mut cache = std::mem::take(&mut self.cache);
            for sprite in sprites {
                let cached = cache.remove(&sprite.session);
                if let Some((tile, cached)) = self.tile(sprite, cached) {
                    self.cache.insert(tile.session.clone(), cached);
                    tiles.push(tile);
                }
            }
        }

        if ann_sprites.is_empty() {
            self.ann_cache.clear();
        } else {
            let mut ann_cache = std::mem::take(&mut self.ann_cache);
            for sprite in ann_sprites {
                let cached = ann_cache.remove(&sprite.tile_key);
                if let Some((tile, cached)) = self.annotation_tile(sprite, cached) {
                    self.ann_cache.insert(tile.session.clone(), cached);
                    tiles.push(tile);
                }
            }
        }

        let mut active_hud_rect = None;
        if hud_sprites.is_empty() {
            self.hud_cache.clear();
        } else {
            let mut hud_cache = std::mem::take(&mut self.hud_cache);
            for sprite in hud_sprites {
                let cached = hud_cache.remove(&sprite.tile_key);
                if let Some((tile, cached, rect)) = self.hud_tile(sprite, cached) {
                    self.hud_cache.insert(tile.session.clone(), cached);
                    active_hud_rect = Some(rect);
                    tiles.push(tile);
                }
            }
        }

        let mut review_geometry = None;
        match review_sprite {
            None => self.review_cache = None,
            Some(sprite) => {
                let cached = self.review_cache.take();
                if let Some((tile, cached, geometry)) = self.review_hud_tile(sprite, cached) {
                    self.review_cache = Some(cached);
                    review_geometry = Some(geometry);
                    // Push last so the ReviewPause confirmation HUD stacks above
                    // cursors, annotations, and passive HUD banners.
                    tiles.push(tile);
                }
            }
        }

        Ok(BuiltFrame {
            tiles,
            hud_rect: active_hud_rect,
            review_geometry,
        })
    }

    fn review_hud_tile(
        &mut self,
        sprite: ReviewHudSprite,
        cached: Option<ReviewHudCached>,
    ) -> Option<(Tile, ReviewHudCached, ReviewHudGeometry)> {
        let display = match sprite.target_rect {
            Some([tx, ty, tw, th]) => {
                let center = (tx + tw / 2.0, ty + th / 2.0);
                *self
                    .displays
                    .iter()
                    .min_by(|a, b| a.distance(center).total_cmp(&b.distance(center)))?
            }
            None => *self.displays.first()?,
        };
        let art_scale = sane_scale(display.scale) as f32;
        let ppu = sane_scale(display.pixels_per_unit);
        let logical_to_desktop = f64::from(art_scale) / ppu;
        let max_width = (((display.width * 0.5).clamp(320.0, 440.0) * ppu) / f64::from(art_scale))
            .round()
            .clamp(280.0, 640.0) as u32;
        let look = ReviewHudLook {
            title: sprite.title.clone(),
            summary: sprite.summary.clone(),
            remaining_secs: sprite.remaining_secs,
            tone: sprite.tone,
            confirm_label: sprite.confirm_label.clone(),
            reject_label: sprite.reject_label.clone(),
            max_width,
            scale: art_scale,
        };
        let cached = match cached.filter(|cached| cached.look == look) {
            Some(cached) => cached,
            None => {
                let mut rendered = rasterize_review_hud(&look);
                self.serial += 1;
                ReviewHudCached {
                    pixels: Arc::new(std::mem::take(&mut rendered.raster.pixels)),
                    look,
                    raster: rendered.raster,
                    confirm_rect_logical: rendered.confirm_rect_logical,
                    reject_rect_logical: rendered.reject_rect_logical,
                    serial: self.serial,
                }
            }
        };

        let tile_w = f64::from(cached.raster.width) / ppu;
        let tile_h = f64::from(cached.raster.height) / ppu;
        let margin = 16.0 * logical_to_desktop;
        let gap = 12.0 * logical_to_desktop;

        let (raw_x, raw_y) = if let Some([tx, ty, tw, th]) = sprite.target_rect {
            let centered_x = tx + (tw - tile_w) / 2.0;
            let above_y = ty - tile_h - gap;
            let target_y = if above_y >= display.y + margin {
                above_y
            } else {
                ty + th + gap
            };
            (centered_x, target_y)
        } else {
            (
                display.x + (display.width - tile_w) / 2.0,
                display.y + margin,
            )
        };

        let x = (clamp_axis(raw_x, display.x, display.width, tile_w, margin) * ppu).round() / ppu;
        let y = (clamp_axis(raw_y, display.y, display.height, tile_h, margin) * ppu).round() / ppu;
        let center = (x + tile_w / 2.0, y + tile_h / 2.0);

        let map_button = |[bx, by, bw, bh]: [f64; 4]| HudBounds {
            x: x + bx * logical_to_desktop,
            y: y + by * logical_to_desktop,
            width: bw * logical_to_desktop,
            height: bh * logical_to_desktop,
        };
        let geometry = ReviewHudGeometry {
            hud: HudBounds {
                x,
                y,
                width: tile_w,
                height: tile_h,
            },
            confirm_button: map_button(cached.confirm_rect_logical),
            reject_button: map_button(cached.reject_rect_logical),
        };

        let tile = Tile {
            x,
            y,
            width: cached.raster.width,
            height: cached.raster.height,
            scale: ppu,
            pixels: cached.pixels.clone(),
            serial: cached.serial,
            session: sprite.tile_key,
            pin: None,
            pose: Pose {
                at: center,
                target: center,
                fill: tone_rgb(sprite.tone),
                label: Some(sprite.title),
                clicks: 0,
                acted: 0,
            },
        };
        let on_screen = self.displays.iter().any(|display| display.shows(&tile));
        on_screen.then_some((tile, cached, geometry))
    }

    fn annotation_tile(
        &mut self,
        sprite: AnnotationSprite,
        cached: Option<AnnotationCached>,
    ) -> Option<(Tile, AnnotationCached)> {
        let [rx, ry, rw, rh] = sprite.rect;
        let center = (rx + rw / 2.0, ry + rh / 2.0);
        let display = *self
            .displays
            .iter()
            .min_by(|a, b| a.distance(center).total_cmp(&b.distance(center)))?;
        let art_scale = sane_scale(display.scale) as f32;
        let ppu = sane_scale(display.pixels_per_unit);
        let logical_w = ((rw * ppu) / f64::from(art_scale)).round().max(1.0) as u32;
        let logical_h = ((rh * ppu) / f64::from(art_scale)).round().max(1.0) as u32;
        let look = AnnotationLook {
            shape: sprite.shape,
            tone: sprite.tone,
            width: logical_w,
            height: logical_h,
            label: sprite.label.clone(),
            scale: art_scale,
        };
        let cached = match cached.filter(|cached| cached.look == look) {
            Some(cached) => cached,
            None => {
                let mut raster = rasterize_annotation(&look);
                self.serial += 1;
                AnnotationCached {
                    pixels: Arc::new(std::mem::take(&mut raster.pixels)),
                    look,
                    raster,
                    serial: self.serial,
                }
            }
        };
        let place = |at: f64, hotspot: i32| ((at * ppu).round() - f64::from(hotspot)) / ppu;
        let tile = Tile {
            x: place(rx, cached.raster.hotspot.0),
            y: place(ry, cached.raster.hotspot.1),
            width: cached.raster.width,
            height: cached.raster.height,
            scale: ppu,
            pixels: cached.pixels.clone(),
            serial: cached.serial,
            session: sprite.tile_key,
            pin: sprite.pin,
            pose: Pose {
                at: center,
                target: center,
                fill: tone_rgb(sprite.tone),
                label: sprite.label,
                clicks: 0,
                acted: 0,
            },
        };
        let on_screen = self.displays.iter().any(|display| display.shows(&tile));
        on_screen.then_some((tile, cached))
    }

    fn hud_tile(
        &mut self,
        sprite: HudSprite,
        cached: Option<HudCached>,
    ) -> Option<(Tile, HudCached, [f64; 4])> {
        let display = match sprite.target_rect {
            Some([tx, ty, tw, th]) => {
                let center = (tx + tw / 2.0, ty + th / 2.0);
                *self
                    .displays
                    .iter()
                    .min_by(|a, b| a.distance(center).total_cmp(&b.distance(center)))?
            }
            None => *self.displays.first()?,
        };
        let art_scale = sane_scale(display.scale) as f32;
        let ppu = sane_scale(display.pixels_per_unit);
        let max_width = (((display.width * 0.6).clamp(240.0, 560.0) * ppu) / f64::from(art_scale))
            .round()
            .clamp(160.0, 640.0) as u32;
        let look = HudTextLook {
            text: sprite.text.clone(),
            max_width,
            scale: art_scale,
        };
        let cached = match cached.filter(|cached| cached.look == look) {
            Some(cached) => cached,
            None => {
                let mut raster = rasterize_hud_text(&look);
                self.serial += 1;
                HudCached {
                    pixels: Arc::new(std::mem::take(&mut raster.pixels)),
                    look,
                    raster,
                    serial: self.serial,
                }
            }
        };
        let tile_w = f64::from(cached.raster.width) / ppu;
        let tile_h = f64::from(cached.raster.height) / ppu;
        let margin = 16.0 * (f64::from(art_scale) / ppu);
        let gap = 10.0 * (f64::from(art_scale) / ppu);

        let (raw_x, raw_y) = match sprite.placement {
            OverlayHudPlacement::TopCenter => (
                display.x + (display.width - tile_w) / 2.0,
                display.y + margin,
            ),
            OverlayHudPlacement::BottomCenter => (
                display.x + (display.width - tile_w) / 2.0,
                display.y + display.height - tile_h - margin,
            ),
            OverlayHudPlacement::NearTarget => {
                if let Some([tx, ty, tw, th]) = sprite.target_rect {
                    let centered_x = tx + (tw - tile_w) / 2.0;
                    let above_y = ty - tile_h - gap;
                    let target_y = if above_y >= display.y + margin {
                        above_y
                    } else {
                        ty + th + gap
                    };
                    (centered_x, target_y)
                } else {
                    (
                        display.x + (display.width - tile_w) / 2.0,
                        display.y + margin,
                    )
                }
            }
        };

        let x = (clamp_axis(raw_x, display.x, display.width, tile_w, margin) * ppu).round() / ppu;
        let y = (clamp_axis(raw_y, display.y, display.height, tile_h, margin) * ppu).round() / ppu;
        let center = (x + tile_w / 2.0, y + tile_h / 2.0);

        let tile = Tile {
            x,
            y,
            width: cached.raster.width,
            height: cached.raster.height,
            scale: ppu,
            pixels: cached.pixels.clone(),
            serial: cached.serial,
            session: sprite.tile_key,
            pin: None,
            pose: Pose {
                at: center,
                target: center,
                fill: [15, 23, 42],
                label: Some(sprite.text),
                clicks: 0,
                acted: 0,
            },
        };
        let on_screen = self.displays.iter().any(|display| display.shows(&tile));
        on_screen.then_some((tile, cached, [x, y, tile_w, tile_h]))
    }

    fn tile(&mut self, sprite: Sprite, cached: Option<Cached>) -> Option<(Tile, Cached)> {
        // Off every display the nearest one sets the scale, and nothing shows.
        let display = *self
            .displays
            .iter()
            .min_by(|a, b| a.distance(sprite.at).total_cmp(&b.distance(sprite.at)))?;
        let look = Look {
            fill: sprite.pose.fill,
            label: sprite.pose.label.clone(),
            ripple: sprite.ripple.map(|progress| progress as f32),
            pressed: sprite.pressed,
            alpha: sprite.alpha as f32,
            scale: sane_scale(display.scale) as f32,
        };
        let cached = match cached.filter(|cached| cached.look == look) {
            Some(cached) => cached,
            None => {
                let mut raster = rasterize(&look)?;
                self.serial += 1;
                Cached {
                    pixels: Arc::new(std::mem::take(&mut raster.pixels)),
                    look,
                    raster,
                    serial: self.serial,
                }
            }
        };
        let scale = sane_scale(display.pixels_per_unit);
        let place = |at: f64, hotspot: i32| ((at * scale).round() - f64::from(hotspot)) / scale;
        let tile = Tile {
            x: place(sprite.at.0, cached.raster.hotspot.0),
            y: place(sprite.at.1, cached.raster.hotspot.1),
            width: cached.raster.width,
            height: cached.raster.height,
            scale,
            pixels: cached.pixels.clone(),
            serial: cached.serial,
            session: sprite.session,
            pin: sprite.pin,
            pose: sprite.pose,
        };
        let on_screen = self.displays.iter().any(|display| display.shows(&tile));
        on_screen.then_some((tile, cached))
    }
}

fn clamp_axis(pos: f64, origin: f64, span: f64, size: f64, margin: f64) -> f64 {
    if size + 2.0 * margin <= span {
        pos.clamp(origin + margin, origin + span - size - margin)
    } else {
        origin + (span - size) / 2.0
    }
}

/// Copy what is visible out of the model, so painting never holds its lock.
fn sprites(cursors: &Cursors) -> Vec<Sprite> {
    let visible = cursors.visible();
    let labels = match settings::badges() {
        BadgeMode::Off => false,
        BadgeMode::Verbose => true,
        BadgeMode::Minimal => visible.len() > 1,
    };
    visible
        .into_iter()
        .filter_map(|(session, cursor, alpha)| {
            Some(Sprite {
                at: cursor.position()?,
                pin: cursor.pin,
                pose: Pose {
                    at: cursor.position()?,
                    target: cursor.target()?,
                    fill: session_fill(session),
                    label: cursor.label.clone().filter(|_| labels && cursor.show_label),
                    clicks: cursor.clicks,
                    acted: cursor.acted,
                },
                ripple: cursor.ripple(),
                pressed: cursor.pressed,
                alpha,
                session: session.clone(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use OverlayCommand::*;

    /// Everything a fake surface was asked to do.
    #[derive(Default)]
    struct Screen {
        frames: Mutex<Vec<Vec<Tile>>>,
        opened: AtomicUsize,
        synced: AtomicUsize,
        fail_next: AtomicBool,
        send_on_open: AtomicBool,
        host: OnceLock<&'static OverlayHost>,
    }

    struct Fake(Arc<Screen>);

    impl OverlaySurface for Fake {
        fn sync_displays(&mut self) -> Result<Vec<Display>, SurfaceLost> {
            self.0.synced.fetch_add(1, Ordering::AcqRel);
            let display = |x, scale| Display {
                x,
                y: 0.0,
                width: 1000.0,
                height: 800.0,
                scale,
                pixels_per_unit: scale,
            };
            Ok(vec![display(0.0, 1.0), display(1000.0, 2.0)])
        }

        fn present(&mut self, tiles: &[Tile]) -> Result<(), SurfaceLost> {
            if self.0.fail_next.swap(false, Ordering::AcqRel) {
                return Err(SurfaceLost("compositor restarted".into()));
            }
            lock(&self.0.frames).push(tiles.to_vec());
            Ok(())
        }

        fn excluded_window_ids(&self) -> Vec<u64> {
            vec![7, 8]
        }
    }

    impl Screen {
        fn frames(&self) -> usize {
            lock(&self.frames).len()
        }

        fn last(&self) -> Vec<Tile> {
            lock(&self.frames).last().cloned().unwrap_or_default()
        }

        /// Wait until the host stopped painting, and return the last frame.
        fn settled(&self) -> Vec<Tile> {
            let host = self.host.get().unwrap();
            // `parked` is cleared before `waking`, so read them in this order.
            while host.waking.load(Ordering::Acquire) || !host.parked.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(5));
            }
            self.last()
        }
    }

    /// A host that takes commands and has no thread yet.
    fn configured(config: CursorConfig) -> &'static OverlayHost {
        let host: &'static OverlayHost = Box::leak(Box::default());
        *lock(&host.model) = Some(Model {
            cursors: Cursors::new(config.reduced_motion, config.idle_hide_ms),
            annotations: OverlayAnnotations::new(),
            review_hud: ReviewPauseHud::new(),
            config,
            at: Instant::now(),
        });
        host
    }

    fn running(config: CursorConfig) -> (&'static OverlayHost, Arc<Screen>) {
        let host = configured(config);
        let screen = Arc::new(Screen::default());
        let surface = screen.clone();
        let _ = screen.host.set(host);
        host.start(move || {
            surface.opened.fetch_add(1, Ordering::AcqRel);
            if surface.send_on_open.load(Ordering::Acquire) {
                host.send("during", SetSessionLabel("Shows nothing".into()));
            }
            Ok(Box::new(Fake(surface.clone())))
        });
        (host, screen)
    }

    /// Until the host has made its last restack after a command.
    const RESTED: Duration = RESTACK_AFTER.saturating_mul(RESTACKS as u32 + 2);

    /// Wait for what `settled` cannot see coming.
    fn eventually(done: impl Fn() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        done()
    }

    fn sessions(tiles: &[Tile]) -> Vec<&str> {
        tiles.iter().map(|tile| tile.session.as_str()).collect()
    }

    #[test]
    fn a_resting_overlay_parks_and_paints_nothing() {
        let (host, screen) = running(CursorConfig::default());
        assert!(host.send("idle-park", SnapTo { x: 10.0, y: 10.0 }));
        assert!(host.send("idle-park", MoveTo { x: 300.0, y: 10.0 }));
        screen.settled();
        let glide = screen.frames();
        // Two commands paint two frames; the rest is the glide, on a busy host too.
        assert!(glide >= 4, "{glide} frames for a 140 ms glide");
        std::thread::sleep(RESTED);
        let rested = screen.frames();
        std::thread::sleep(Duration::from_millis(600));
        assert_eq!(screen.frames(), rested, "an idle overlay paints no frame");
        assert_eq!(host.frames() as usize, rested);
    }

    #[test]
    fn a_cursor_is_restacked_a_few_times_and_then_parks() {
        for (pin, command) in [(None, Unpin), (Some(42), PinAbove(42))] {
            let (host, screen) = running(CursorConfig::default());
            host.send("restack", SnapTo { x: 10.0, y: 10.0 });
            host.send("restack", command);
            std::thread::sleep(RESTED);
            let frames = screen.frames();
            assert!(frames > usize::from(RESTACKS) && frames <= usize::from(RESTACKS) + 2);
            let serials: Vec<u64> = lock(&screen.frames).iter().map(|f| f[0].serial).collect();
            assert!(
                serials.iter().all(|s| *s == serials[0]),
                "nothing repainted"
            );
            std::thread::sleep(RESTACK_AFTER * 3);
            assert_eq!(screen.frames(), frames);
            assert_eq!(screen.last()[0].pin, pin);
        }
    }

    #[test]
    fn hiding_clears_once_and_parks_and_showing_paints_the_next_glide() {
        let (host, screen) = running(CursorConfig::default());
        host.send("toggle", SnapTo { x: 10.0, y: 10.0 });
        assert_eq!(screen.settled().len(), 1);
        assert!(host.may_show_pixels());
        std::thread::sleep(RESTED);

        let before = screen.frames();
        host.send("toggle", SetEnabled(false));
        assert!(!host.is_enabled("toggle"), "the next read sees the change");
        assert!(screen.settled().is_empty());
        assert_eq!(screen.frames(), before + 1, "one clear frame");
        assert!(!host.may_show_pixels());
        // A hidden cursor still follows its session, without any frame.
        host.send("toggle", MoveTo { x: 50.0, y: 10.0 });
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(screen.frames(), before + 1);

        host.send("toggle", SetEnabled(true));
        host.send("toggle", MoveTo { x: 700.0, y: 10.0 });
        let tiles = screen.settled();
        assert!(screen.frames() >= before + 4, "the glide is painted");
        assert_eq!(tiles[0].pose.target, (700.0, 10.0));
    }

    #[test]
    fn a_moving_cursor_keeps_its_pixels_and_its_tile_stays_small() {
        let (host, screen) = running(CursorConfig::default());
        host.send("tile", SnapTo { x: 100.0, y: 100.0 });
        host.send("tile", MoveTo { x: 900.0, y: 700.0 });
        screen.settled();
        let frames = lock(&screen.frames);
        let glide: Vec<&Tile> = frames.iter().map(|tiles| &tiles[0]).collect();
        assert!(glide.iter().all(|tile| tile.serial == glide[0].serial));
        assert!(glide.iter().all(|tile| tile.width * tile.height < 64 * 64));
        assert!(glide.windows(2).all(|pair| pair[1].x >= pair[0].x));
    }

    #[test]
    fn a_tile_uses_the_scale_of_the_display_under_the_hotspot() {
        let (host, screen) = running(CursorConfig::default());
        host.send("scale", SnapTo { x: 999.0, y: 100.0 });
        let low = screen.settled().remove(0);
        host.send(
            "scale",
            SnapTo {
                x: 1000.0,
                y: 100.0,
            },
        );
        let high = screen.settled().remove(0);
        assert_eq!((low.scale, high.scale), (1.0, 2.0));
        assert_eq!(high.width, low.width * 2);
        // Both put the hotspot on the requested point.
        assert_eq!(low.x + f64::from(low.width) / 2.0, 999.0);
        assert_eq!(high.x + f64::from(high.width) / 4.0, 1000.0);
        host.send(
            "scale",
            SnapTo {
                x: 5000.0,
                y: 5000.0,
            },
        );
        assert!(screen.settled().is_empty(), "off every display");
    }

    #[test]
    fn a_changed_layout_is_read_at_once() {
        let (host, screen) = running(CursorConfig::default());
        host.send("layout", SnapTo { x: 10.0, y: 10.0 });
        screen.settled();
        let synced = screen.synced.load(Ordering::Acquire);
        host.displays_changed();
        screen.settled();
        assert_eq!(screen.synced.load(Ordering::Acquire), synced + 1);
    }

    #[test]
    fn sessions_come_and_go_without_touching_each_other() {
        let (host, screen) = running(CursorConfig::default());
        for (key, x) in [("multi-a", 10.0), ("multi-b", 200.0), ("multi-c", 400.0)] {
            host.send(key, SnapTo { x, y: 50.0 });
            host.send(key, SetSessionLabel(key.into()));
        }
        let tiles = screen.settled();
        assert_eq!(sessions(&tiles), ["multi-a", "multi-b", "multi-c"]);
        let fills: Vec<_> = tiles.iter().map(|tile| tile.pose.fill).collect();
        assert!(fills[0] != fills[1] && fills[1] != fills[2]);
        // Several agent cursors carry their names; a single one does not.
        assert_eq!(tiles[1].pose.label.as_deref(), Some("multi-b"));

        host.send("multi-a", SetEnabled(false));
        host.remove("multi-b");
        let tiles = screen.settled();
        assert_eq!(sessions(&tiles), ["multi-c"]);
        assert_eq!(tiles[0].pose.label, None);
        assert_eq!(host.position("multi-b"), None);
        assert_eq!(host.position("multi-a"), Some((10.0, 50.0)));
    }

    #[test]
    fn an_ended_or_human_session_draws_nothing() {
        use cua_driver_core::agent_cursor::{forget_input_origin, set_input_origin, InputOrigin};
        let (host, screen) = running(CursorConfig::default());
        host.send("late-ended", SnapTo { x: 1.0, y: 1.0 });
        screen.settled();
        session::fire_session_end("late-ended");
        host.remove("late-ended");
        assert!(!host.send("late-ended", SnapTo { x: 2.0, y: 2.0 }));
        assert!(screen.settled().is_empty());

        set_input_origin("late-human", InputOrigin::Human);
        assert!(!host.send("late-human", SnapTo { x: 2.0, y: 2.0 }));
        assert_eq!(
            controllable("late-human"),
            Err(OverlayUnavailableReason::SuppressedForSession)
        );
        forget_input_origin("late-human");
        assert!(!host.send("", SnapTo { x: 2.0, y: 2.0 }));
    }

    #[test]
    fn a_capture_conceals_every_cursor_until_it_is_done() {
        let (host, screen) = running(CursorConfig::default());
        host.send("conceal", SnapTo { x: 10.0, y: 10.0 });
        screen.settled();
        assert_eq!(host.excluded_window_ids(), [7, 8]);
        assert!(host.owns_window(8) && !host.owns_window(9));
        let concealed = host.conceal(Duration::from_secs(2)).unwrap();
        assert_eq!(sessions(&concealed.tiles), ["conceal"]);
        assert!(screen.last().is_empty() && !host.may_show_pixels());
        let frames = screen.frames();
        host.send("conceal", MoveTo { x: 90.0, y: 10.0 });
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(screen.frames(), frames, "no frame during the capture");
        drop(concealed);
        assert!(eventually(|| sessions(&screen.last()) == ["conceal"]));
    }

    #[test]
    fn a_lost_surface_is_reopened_with_the_same_cursors() {
        let (host, screen) = running(CursorConfig::default());
        host.send("reopen", SnapTo { x: 10.0, y: 10.0 });
        screen.settled();
        screen.fail_next.store(true, Ordering::Release);
        host.send("reopen", SnapTo { x: 20.0, y: 10.0 });
        assert_eq!(sessions(&screen.settled()), ["reopen"]);
        assert_eq!(screen.opened.load(Ordering::Acquire), 2);
    }

    #[tokio::test]
    async fn a_command_during_a_wake_does_not_silence_the_next_one() {
        let (host, screen) = running(CursorConfig::default());
        screen.settled();
        // A frame that is still due would wake the host anyway.
        std::thread::sleep(FRAME * 3);
        // The surface opens while the host thread handles its wakes.
        screen.send_on_open.store(true, Ordering::Release);
        assert_eq!(host.ensure_ready().await, Ok(()));
        // So would the restacks of a cursor on screen: there is none yet.
        assert!(eventually(|| host.parked.load(Ordering::Acquire)));
        host.send("next", SnapTo { x: 90.0, y: 10.0 });
        assert!(
            eventually(|| sessions(&screen.last()) == ["next"]),
            "a lost wake"
        );
    }

    #[tokio::test]
    async fn an_overlay_that_is_off_or_has_no_display_refuses_without_blocking() {
        let off: &'static OverlayHost = Box::leak(Box::default());
        off.init(CursorConfig {
            enabled: false,
            ..CursorConfig::default()
        });
        off.start(|| unreachable!("a disabled overlay opens no surface"));
        let not_enabled = Err(OverlayUnavailableReason::NotEnabledByHost);
        assert_eq!(off.ensure_ready().await, not_enabled);
        assert!(!off.send("off", SnapTo { x: 1.0, y: 1.0 }));
        assert!(!off.is_enabled("off"));
        assert!(off.conceal(Duration::ZERO).unwrap().tiles.is_empty());

        let absent: &'static OverlayHost = Box::leak(Box::default());
        assert_eq!(absent.ensure_ready().await, not_enabled, "never set up");
        let headless: &'static OverlayHost = Box::leak(Box::default());
        headless.init(CursorConfig::default());
        headless.start(|| Err(OverlayUnavailableReason::NoDisplay));
        assert_eq!(
            headless.set_enabled("headless", true).await,
            Err(OverlayUnavailableReason::NoDisplay)
        );
        assert!(!headless.send("headless", SnapTo { x: 1.0, y: 1.0 }));
        clear_sink();
    }

    fn clear_sink() {
        cua_driver_core::cursor_events::clear_cursor_event_sink();
    }

    #[tokio::test]
    async fn the_surface_opens_for_the_first_cursor_or_a_readiness_check_only() {
        let (host, screen) = running(CursorConfig::default());
        host.send("lazy", SetSessionLabel("Lazy".into()));
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(screen.opened.load(Ordering::Acquire), 0);
        assert_eq!(host.ensure_ready().await, Ok(()));
        assert_eq!(screen.opened.load(Ordering::Acquire), 1);
        assert_eq!(host.set_enabled("lazy", false).await, Ok(()));
        assert!(!host.is_enabled("lazy"));
    }

    #[tokio::test]
    async fn a_readiness_check_before_the_start_opens_the_surface_once_started() {
        let host = configured(CursorConfig::default());
        let opened = Arc::new(AtomicU64::new(0));
        let mut ready = std::pin::pin!(host.ensure_ready());
        // Polled once, the check has asked and waits for a thread to answer.
        tokio::select! {
            biased;
            early = &mut ready => panic!("answered before the start: {early:?}"),
            () = std::future::ready(()) => {}
        }
        assert!(host.control.get().is_none());
        let opens = opened.clone();
        host.start(move || {
            opens.fetch_add(1, Ordering::AcqRel);
            Blank::open()
        });
        assert_eq!(ready.await, Ok(()));
        assert_eq!(opened.load(Ordering::Acquire), 1);
    }

    #[test]
    fn annotations_and_hud_present_without_cursor_and_preserve_serial() {
        use crate::annotations::{annotation_tile_key, hud_tile_key};
        use cua_driver_contract::{OverlayShape, OverlayTone};

        let (host, screen) = running(CursorConfig::default());
        let ann = ResolvedAnnotation {
            id: "save-btn".to_owned(),
            shape: OverlayShape::Box,
            rect: [120.0, 140.0, 96.0, 36.0],
            label: Some("Save".to_owned()),
            tone: OverlayTone::Focus,
            ttl: Duration::from_secs(5),
            pin: None,
        };
        let hud = ResolvedHudText {
            text: "Guide mode: click Save".to_owned(),
            placement: OverlayHudPlacement::TopCenter,
            ttl: Duration::from_secs(5),
            target_rect: None,
        };

        assert!(host.set_annotations("s1", vec![ann.clone()]));
        assert!(host.set_hud_text("s1", hud.clone()));
        let tiles = screen.settled();
        let ann_key = annotation_tile_key("s1", "save-btn");
        let hud_key = hud_tile_key("s1");
        assert_eq!(sessions(&tiles), [ann_key.as_str(), hud_key.as_str()]);
        assert!(host.may_show_pixels());
        assert_eq!(host.annotation_counts("s1"), (1, true));

        let ann_serial = tiles[0].serial;
        let hud_serial = tiles[1].serial;

        // Re-submitting identical visuals preserves Tile.serial so surfaces only move.
        assert!(host.set_annotations("s1", vec![ann]));
        assert!(host.set_hud_text("s1", hud));
        let next_tiles = screen.settled();
        assert_eq!(next_tiles.len(), 2);
        assert_eq!(next_tiles[0].serial, ann_serial);
        assert_eq!(next_tiles[1].serial, hud_serial);
    }

    #[test]
    fn annotation_and_hud_ttl_expiry_clears_tiles_and_parks_host_thread() {
        use cua_driver_contract::{OverlayShape, OverlayTone};

        let (host, screen) = running(CursorConfig::default());
        assert!(host.set_annotations(
            "ttl-session",
            vec![ResolvedAnnotation {
                id: "hint".to_owned(),
                shape: OverlayShape::Highlight,
                rect: [60.0, 60.0, 120.0, 40.0],
                label: None,
                tone: OverlayTone::Info,
                ttl: Duration::from_millis(250),
                pin: None,
            }],
        ));
        assert!(host.set_hud_text(
            "ttl-session",
            ResolvedHudText {
                text: "Temporary hint".to_owned(),
                placement: OverlayHudPlacement::BottomCenter,
                ttl: Duration::from_millis(250),
                target_rect: None,
            },
        ));
        assert_eq!(screen.settled().len(), 2);
        assert!(host.active_hud_rect().is_some());

        assert!(
            eventually(|| screen.last().is_empty() && !host.may_show_pixels()),
            "expired annotation and HUD must clear automatically"
        );
        assert!(
            eventually(|| host.parked.load(Ordering::Acquire)),
            "host thread must park once all annotations/HUD expire"
        );
        assert_eq!(host.active_hud_rect(), None);
        let settled_frames = screen.frames();
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(
            screen.frames(),
            settled_frames,
            "parked host thread paints zero extra frames after expiry"
        );
    }

    #[test]
    fn conceal_hides_and_restores_cursor_annotations_and_hud_together() {
        use crate::annotations::{annotation_tile_key, hud_tile_key};
        use cua_driver_contract::{OverlayShape, OverlayTone};

        let (host, screen) = running(CursorConfig::default());
        assert!(host.send("combo", SnapTo { x: 40.0, y: 40.0 }));
        assert!(host.set_annotations(
            "combo",
            vec![ResolvedAnnotation {
                id: "target".to_owned(),
                shape: OverlayShape::Circle,
                rect: [200.0, 200.0, 80.0, 80.0],
                label: Some("Target".to_owned()),
                tone: OverlayTone::Warning,
                ttl: Duration::from_secs(10),
                pin: None,
            }],
        ));
        assert!(host.set_hud_text(
            "combo",
            ResolvedHudText {
                text: "Confirm action".to_owned(),
                placement: OverlayHudPlacement::NearTarget,
                ttl: Duration::from_secs(10),
                target_rect: Some([200.0, 200.0, 80.0, 80.0]),
            },
        ));
        let tiles = screen.settled();
        let ann_key = annotation_tile_key("combo", "target");
        let hud_key = hud_tile_key("combo");
        assert_eq!(
            sessions(&tiles),
            ["combo", ann_key.as_str(), hud_key.as_str()]
        );
        assert!(host.active_hud_rect().is_some());

        let concealed = host.conceal(Duration::from_secs(2)).unwrap();
        assert_eq!(
            sessions(&concealed.tiles),
            ["combo", ann_key.as_str(), hud_key.as_str()]
        );
        assert!(screen.last().is_empty());
        assert!(!host.may_show_pixels());
        assert_eq!(host.active_hud_rect(), None);

        drop(concealed);
        assert!(eventually(|| {
            sessions(&screen.last()) == ["combo", ann_key.as_str(), hud_key.as_str()]
                && host.may_show_pixels()
                && host.active_hud_rect().is_some()
        }));
    }

    #[test]
    fn ff4_excluded_window_ids_and_lock_free_hud_rect_cover_annotations_and_review_override() {
        use cua_driver_contract::{OverlayShape, OverlayTone};

        struct DynamicSurface {
            tile_windows: Vec<u64>,
        }

        impl OverlaySurface for DynamicSurface {
            fn sync_displays(&mut self) -> Result<Vec<Display>, SurfaceLost> {
                Ok(vec![Display {
                    x: 0.0,
                    y: 0.0,
                    width: 1280.0,
                    height: 800.0,
                    scale: 1.0,
                    pixels_per_unit: 1.0,
                }])
            }

            fn present(&mut self, tiles: &[Tile]) -> Result<(), SurfaceLost> {
                self.tile_windows = (0..tiles.len()).map(|i| 1000 + i as u64).collect();
                Ok(())
            }

            fn excluded_window_ids(&self) -> Vec<u64> {
                self.tile_windows.clone()
            }
        }

        let host = configured(CursorConfig::default());
        host.start(|| {
            Ok(Box::new(DynamicSurface {
                tile_windows: Vec::new(),
            }))
        });

        assert!(host.set_annotations(
            "ff4",
            vec![
                ResolvedAnnotation {
                    id: "a1".to_owned(),
                    shape: OverlayShape::Box,
                    rect: [40.0, 50.0, 100.0, 40.0],
                    label: None,
                    tone: OverlayTone::Info,
                    ttl: Duration::from_secs(10),
                    pin: None,
                },
                ResolvedAnnotation {
                    id: "a2".to_owned(),
                    shape: OverlayShape::Arrow,
                    rect: [300.0, 200.0, 60.0, 60.0],
                    label: Some("Here".to_owned()),
                    tone: OverlayTone::Danger,
                    ttl: Duration::from_secs(10),
                    pin: None,
                },
            ],
        ));
        assert!(host.set_hud_text(
            "ff4",
            ResolvedHudText {
                text: "FF-4 exclusion check".to_owned(),
                placement: OverlayHudPlacement::TopCenter,
                ttl: Duration::from_secs(10),
                target_rect: None,
            },
        ));

        assert!(eventually(|| host.excluded_window_ids() == [1000, 1001, 1002]));
        assert!(host.owns_window(1000) && host.owns_window(1001) && host.owns_window(1002));

        let banner_rect = host.active_hud_rect().expect("HUD banner rect must be published");
        assert!(banner_rect[2] > 0.0 && banner_rect[3] > 0.0);
        assert!(banner_rect[0] >= 0.0 && banner_rect[1] >= 0.0);

        // ReviewPause HUD bounds take precedence over the HUD banner without blocking reads.
        let review_rect = [400.0, 300.0, 320.0, 140.0];
        host.set_review_hud_rect(Some(review_rect));
        assert_eq!(host.active_hud_rect(), Some(review_rect));
        host.set_review_hud_rect(None);
        assert_eq!(host.active_hud_rect(), Some(banner_rect));

        // Removing the session clears both its annotations and its HUD cleanly.
        host.remove("ff4");
        assert!(eventually(|| host.excluded_window_ids().is_empty()));
        assert_eq!(host.active_hud_rect(), None);
        assert_eq!(host.annotation_counts("ff4"), (0, false));
    }

    #[test]
    fn review_hud_presents_publishes_geometry_conceals_excludes_and_parks_on_expiry() {
        use crate::review_hud::review_hud_tile_key;
        use cua_driver_contract::OverlayTone;
        use cua_driver_core::user_takeover::ReviewHudHit;

        let (host, screen) = running(CursorConfig::default());
        let long_req = ReviewHudRequest {
            review_id: "rev-host-1".to_owned(),
            title: "Confirm Send".to_owned(),
            summary: "Send email to finance@example.com".to_owned(),
            tone: OverlayTone::Danger,
            target_rect: Some([360.0, 260.0, 120.0, 40.0]),
            confirm_label: None,
            reject_label: None,
            ttl: Duration::from_secs(15),
        };

        assert!(host.show_review_hud("s-review", long_req.clone()));
        assert!(host.has_active_review_hud());
        let key = review_hud_tile_key("s-review");
        assert!(eventually(|| {
            sessions(&screen.last()) == [key.as_str()]
                && host.active_review_hud_geometry().is_some()
        }));

        let tiles = screen.last();
        assert_eq!(sessions(&tiles), [key.as_str()]);
        let first_serial = tiles[0].serial;
        assert!(host.may_show_pixels());
        assert_eq!(host.excluded_window_ids(), [7, 8]);

        let geom = host
            .active_review_hud_geometry()
            .expect("review geometry published");
        assert!(geom.is_valid());
        assert_eq!(
            host.active_hud_rect(),
            Some([geom.hud.x, geom.hud.y, geom.hud.width, geom.hud.height])
        );
        let confirm_cx = geom.confirm_button.x + geom.confirm_button.width / 2.0;
        let confirm_cy = geom.confirm_button.y + geom.confirm_button.height / 2.0;
        let reject_cx = geom.reject_button.x + geom.reject_button.width / 2.0;
        let reject_cy = geom.reject_button.y + geom.reject_button.height / 2.0;
        assert_eq!(geom.hit_test(confirm_cx, confirm_cy), ReviewHudHit::ConfirmButton);
        assert_eq!(geom.hit_test(reject_cx, reject_cy), ReviewHudHit::RejectButton);

        // Re-submitting identical review within the same countdown second preserves Tile.serial.
        assert!(host.show_review_hud("s-review", long_req));
        let next_tiles = screen.settled();
        assert_eq!(sessions(&next_tiles), [key.as_str()]);
        assert_eq!(next_tiles[0].serial, first_serial);

        // Conceal hides the review tile and clears active geometry; dropping restores both (FF-4).
        let concealed = host.conceal(Duration::from_secs(2)).unwrap();
        assert_eq!(sessions(&concealed.tiles), [key.as_str()]);
        assert!(screen.last().is_empty());
        assert!(!host.may_show_pixels());
        assert_eq!(host.active_review_hud_geometry(), None);
        drop(concealed);
        assert!(eventually(|| {
            sessions(&screen.last()) == [key.as_str()]
                && host.active_review_hud_geometry().is_some()
        }));

        // Replacing with a short TTL clears tile + atomic geometry and parks HostThread cleanly.
        assert!(host.show_review_hud(
            "s-review",
            ReviewHudRequest {
                review_id: "rev-short".to_owned(),
                title: "Short review".to_owned(),
                summary: "Expires quickly".to_owned(),
                tone: OverlayTone::Warning,
                target_rect: None,
                confirm_label: Some("Allow".to_owned()),
                reject_label: Some("Deny".to_owned()),
                ttl: Duration::from_millis(220),
            },
        ));
        assert!(eventually(|| {
            screen.last().is_empty()
                && !host.may_show_pixels()
                && !host.has_active_review_hud()
                && host.active_review_hud_geometry().is_none()
                && host.active_hud_rect().is_none()
        }));
        assert!(
            eventually(|| host.parked.load(Ordering::Acquire)),
            "host thread must park once ReviewPause HUD expires"
        );
        let settled_frames = screen.frames();
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(
            screen.frames(),
            settled_frames,
            "parked host thread paints zero extra frames after review HUD expiry"
        );
    }
}
