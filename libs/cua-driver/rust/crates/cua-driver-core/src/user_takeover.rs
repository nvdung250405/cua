// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Platform-neutral User-First Auto-Yield policy, HUD-Aware Arbitration, and
//! Global Kill-Switch matching for `--profile copilot`.
//!
//! This module contains zero OS syscalls and zero dependencies on
//! `cursor-overlay`: platform crates feed [`HumanInputEvent`]s from their
//! low-level hooks and the runtime passes optional [`HudBounds`] snapshots
//! during `ReviewPause` so clicking Confirm inside the HUD never triggers
//! accidental `user_takeover`.

use std::ops::{BitOr, BitOrAssign};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

use cua_driver_contract::{
    CopilotContractError, Platform, SessionArbitrationState, TakeoverReason, TakeoverTrigger,
    UserTakeoverConfig, UserTakeoverInterrupt, DEFAULT_KILL_SWITCH_LINUX,
    DEFAULT_KILL_SWITCH_MACOS, DEFAULT_KILL_SWITCH_WINDOWS,
};

/// Monotonic timestamp in microseconds relative to a process-local origin,
/// shared across all platform takeover hooks and the arbiter.
pub fn monotonic_now_us() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = *ORIGIN.get_or_init(Instant::now);
    u64::try_from(origin.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// Axis-aligned desktop rectangle `[x, y, width, height]` of an active HUD
/// window (such as `ReviewPause`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudBounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl HudBounds {
    /// Construct validated bounds from `[x, y, width, height]`, rejecting
    /// non-finite coordinates or non-positive area.
    pub fn from_array(rect: [f64; 4]) -> Option<Self> {
        let [x, y, width, height] = rect;
        if x.is_finite()
            && y.is_finite()
            && width.is_finite()
            && height.is_finite()
            && width > 0.0
            && height > 0.0
        {
            Some(Self {
                x,
                y,
                width,
                height,
            })
        } else {
            None
        }
    }

    /// Inclusive hit test for desktop coordinates `(x, y)`.
    pub fn contains(&self, x: f64, y: f64) -> bool {
        x.is_finite()
            && y.is_finite()
            && x >= self.x
            && x <= self.x + self.width
            && y >= self.y
            && y <= self.y + self.height
    }

    /// True when coordinates and dimensions are finite with positive area.
    pub fn is_valid(&self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
    }

    /// True when `inner` lies entirely inside `self` (within floating-point
    /// rounding epsilon).
    pub fn contains_bounds(&self, inner: &Self) -> bool {
        const EPS: f64 = 1e-6;
        self.is_valid()
            && inner.is_valid()
            && inner.x >= self.x - EPS
            && inner.y >= self.y - EPS
            && inner.x + inner.width <= self.x + self.width + EPS
            && inner.y + inner.height <= self.y + self.height + EPS
    }
}

/// Complete desktop geometry of an active `ReviewPause` confirmation HUD,
/// separating its outer frame from its Confirm and Reject buttons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReviewHudGeometry {
    pub hud: HudBounds,
    pub confirm_button: HudBounds,
    pub reject_button: HudBounds,
}

/// Hit-test classification for a desktop pointer event against a
/// [`ReviewHudGeometry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewHudHit {
    ConfirmButton,
    RejectButton,
    HudBody,
    Outside,
}

impl ReviewHudGeometry {
    /// True when all three rectangles are finite with positive area and both
    /// buttons sit inside `hud`.
    pub fn is_valid(&self) -> bool {
        self.hud.is_valid()
            && self.confirm_button.is_valid()
            && self.reject_button.is_valid()
            && self.hud.contains_bounds(&self.confirm_button)
            && self.hud.contains_bounds(&self.reject_button)
    }

    /// Classify desktop coordinates `(x, y)` into Confirm button, Reject
    /// button, inert HUD body, or outside the HUD.
    pub fn hit_test(&self, x: f64, y: f64) -> ReviewHudHit {
        if !x.is_finite() || !y.is_finite() || !self.is_valid() {
            return ReviewHudHit::Outside;
        }
        if self.confirm_button.contains(x, y) {
            ReviewHudHit::ConfirmButton
        } else if self.reject_button.contains(x, y) {
            ReviewHudHit::RejectButton
        } else if self.hud.contains(x, y) {
            ReviewHudHit::HudBody
        } else {
            ReviewHudHit::Outside
        }
    }
}

/// Lock-free reader / serialized writer seqlock storing an optional
/// [`ReviewHudGeometry`].
///
/// Readers (`load`) execute pure atomic loads with at most 8 spin retries and
/// never acquire any mutex, making them safe inside `< 50 us` OS input hooks.
pub struct AtomicReviewHudGeometry {
    /// Even = consistent snapshot, odd = write in progress.
    seq: AtomicU64,
    active: AtomicBool,
    bits: [AtomicU64; 12],
    writer: Mutex<()>,
}

impl AtomicReviewHudGeometry {
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            active: AtomicBool::new(false),
            bits: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            writer: Mutex::new(()),
        }
    }

    /// Publish a validated geometry snapshot or clear the slot (`None` or
    /// invalid geometry clears `active`).
    pub fn store(&self, geometry: Option<ReviewHudGeometry>) {
        let _guard = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        let valid = geometry.filter(ReviewHudGeometry::is_valid);
        self.seq.fetch_add(1, Ordering::AcqRel);
        if let Some(g) = valid {
            let values = [
                g.hud.x,
                g.hud.y,
                g.hud.width,
                g.hud.height,
                g.confirm_button.x,
                g.confirm_button.y,
                g.confirm_button.width,
                g.confirm_button.height,
                g.reject_button.x,
                g.reject_button.y,
                g.reject_button.width,
                g.reject_button.height,
            ];
            for (slot, value) in self.bits.iter().zip(values) {
                slot.store(value.to_bits(), Ordering::Relaxed);
            }
            self.active.store(true, Ordering::Relaxed);
        } else {
            self.active.store(false, Ordering::Relaxed);
        }
        self.seq.fetch_add(1, Ordering::Release);
    }

    /// Lock-free snapshot read safe from low-level OS hook callbacks.
    pub fn load(&self) -> Option<ReviewHudGeometry> {
        for _ in 0..8 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let active = self.active.load(Ordering::Relaxed);
            let snapshot = if active {
                let mut v = [0.0f64; 12];
                for (dst, slot) in v.iter_mut().zip(&self.bits) {
                    *dst = f64::from_bits(slot.load(Ordering::Relaxed));
                }
                Some(ReviewHudGeometry {
                    hud: HudBounds {
                        x: v[0],
                        y: v[1],
                        width: v[2],
                        height: v[3],
                    },
                    confirm_button: HudBounds {
                        x: v[4],
                        y: v[5],
                        width: v[6],
                        height: v[7],
                    },
                    reject_button: HudBounds {
                        x: v[8],
                        y: v[9],
                        width: v[10],
                        height: v[11],
                    },
                })
            } else {
                None
            };
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return snapshot.filter(ReviewHudGeometry::is_valid);
            }
            std::hint::spin_loop();
        }
        None
    }
}

impl Default for AtomicReviewHudGeometry {
    fn default() -> Self {
        Self::new()
    }
}

static ACTIVE_REVIEW_HUD_GEOMETRY: AtomicReviewHudGeometry = AtomicReviewHudGeometry::new();

/// Publish or clear the process-wide `ReviewPause` HUD geometry read lock-free
/// by platform low-level input hooks (`WH_MOUSE_LL`, `CGEventTap`).
pub fn set_active_review_hud_geometry(geometry: Option<ReviewHudGeometry>) {
    ACTIVE_REVIEW_HUD_GEOMETRY.store(geometry);
}

/// Lock-free read of the currently displayed `ReviewPause` HUD geometry.
pub fn active_review_hud_geometry() -> Option<ReviewHudGeometry> {
    ACTIVE_REVIEW_HUD_GEOMETRY.load()
}

/// A real (non-agent) human input event emitted by a platform takeover hook.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HumanInputEvent {
    PointerMove { x: f64, y: f64, monotonic_us: u64 },
    PointerButton { x: f64, y: f64, monotonic_us: u64 },
    KeyDown { monotonic_us: u64 },
    KillSwitch { monotonic_us: u64 },
}

impl HumanInputEvent {
    pub const fn monotonic_us(&self) -> u64 {
        match *self {
            Self::PointerMove { monotonic_us, .. }
            | Self::PointerButton { monotonic_us, .. }
            | Self::KeyDown { monotonic_us }
            | Self::KillSwitch { monotonic_us } => monotonic_us,
        }
    }
}

/// Runtime capability reported by the OS takeover hook on startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TakeoverHookCapability {
    /// Low-level OS event hook installed (`CGEventTap`, `WH_*_LL`, X11 `XI_Raw*`).
    EventDriven,
    /// Graceful polling fallback (for example macOS `hid_activity` without
    /// `CGEventTap` permission).
    PollingFallback { interval_ms: u64 },
    /// No global human-input hook is available on this session (for example
    /// Wayland without an input-capture portal); `ActuationProfile::Fast` is
    /// refused (QAS-6).
    Unavailable { reason: &'static str },
}

impl TakeoverHookCapability {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::EventDriven => "event_driven",
            Self::PollingFallback { .. } => "polling_fallback",
            Self::Unavailable { .. } => "unavailable",
        }
    }
}

/// Structured yield record produced when the arbiter hands control back to the
/// human user without terminating the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TakeoverYield {
    pub reason: TakeoverReason,
    pub trigger: TakeoverTrigger,
    pub session_state: SessionArbitrationState,
    pub event_monotonic_us: u64,
    pub takeover_latency_us: u64,
}

impl TakeoverYield {
    /// Convert this yield decision into the wire-level
    /// `notifications/cua/interrupt` payload.
    pub const fn into_interrupt(
        self,
        target_epoch: u64,
        unattempted_actions: usize,
    ) -> UserTakeoverInterrupt {
        UserTakeoverInterrupt {
            reason: self.reason,
            trigger: self.trigger,
            target_epoch,
            session_state: self.session_state,
            monotonic_us: self.event_monotonic_us,
            unattempted_actions,
        }
    }
}

/// Result of feeding one [`HumanInputEvent`] to [`TakeoverArbiter::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArbitrationDecision {
    /// Event is below threshold, already paused, or `auto_yield` is off.
    Ignore,
    /// Pointer interaction landed inside the `ReviewPause` HUD and was
    /// intentionally exempted so the user can click Confirm/Reject.
    ExemptHudInteraction,
    /// Agent must immediately pause its action queue and notify the model.
    Yield(TakeoverYield),
}

/// Result of feeding one [`HumanInputEvent`] to
/// [`TakeoverArbiter::evaluate_review_input`] while a `ReviewPause` HUD is
/// awaiting human confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewInputOutcome {
    /// User clicked the Confirm button inside the `ReviewPause` HUD.
    ConfirmClick,
    /// User clicked the Reject button inside the `ReviewPause` HUD.
    RejectClick,
    /// User moved the pointer or clicked inert HUD chrome (0% `user_takeover`).
    ExemptHudInteraction,
    /// Pointer motion outside the HUD has not exceeded `mouse_threshold_px` yet,
    /// or the arbiter is already paused.
    Ignore,
    /// User interacted outside the HUD, typed a key, or pressed the Global
    /// Kill-Switch; session transitions to `PausedByUser` and the pending
    /// action fails closed as rejected.
    ExternalTakeover(TakeoverYield),
}

/// Compact bitmask of keyboard modifiers for allocation-free hook matching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ModifierMask(u8);

impl ModifierMask {
    pub const NONE: Self = Self(0);
    pub const CTRL: Self = Self(1 << 0);
    pub const ALT: Self = Self(1 << 1);
    pub const SHIFT: Self = Self(1 << 2);
    pub const CMD: Self = Self(1 << 3);

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for ModifierMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for ModifierMask {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

fn canonical_key_name(token: &str) -> Option<&'static str> {
    match token {
        "a" => Some("a"),
        "b" => Some("b"),
        "c" => Some("c"),
        "d" => Some("d"),
        "e" => Some("e"),
        "f" => Some("f"),
        "g" => Some("g"),
        "h" => Some("h"),
        "i" => Some("i"),
        "j" => Some("j"),
        "k" => Some("k"),
        "l" => Some("l"),
        "m" => Some("m"),
        "n" => Some("n"),
        "o" => Some("o"),
        "p" => Some("p"),
        "q" => Some("q"),
        "r" => Some("r"),
        "s" => Some("s"),
        "t" => Some("t"),
        "u" => Some("u"),
        "v" => Some("v"),
        "w" => Some("w"),
        "x" => Some("x"),
        "y" => Some("y"),
        "z" => Some("z"),
        "0" => Some("0"),
        "1" => Some("1"),
        "2" => Some("2"),
        "3" => Some("3"),
        "4" => Some("4"),
        "5" => Some("5"),
        "6" => Some("6"),
        "7" => Some("7"),
        "8" => Some("8"),
        "9" => Some("9"),
        "esc" | "escape" => Some("esc"),
        "backspace" | "bs" => Some("backspace"),
        "pause" | "break" => Some("pause"),
        "delete" | "del" => Some("delete"),
        "enter" | "return" | "ret" => Some("enter"),
        "tab" => Some("tab"),
        "space" | "spacebar" => Some("space"),
        "f1" => Some("f1"),
        "f2" => Some("f2"),
        "f3" => Some("f3"),
        "f4" => Some("f4"),
        "f5" => Some("f5"),
        "f6" => Some("f6"),
        "f7" => Some("f7"),
        "f8" => Some("f8"),
        "f9" => Some("f9"),
        "f10" => Some("f10"),
        "f11" => Some("f11"),
        "f12" => Some("f12"),
        _ => None,
    }
}

/// Normalized Global Kill-Switch chord (`modifiers + key`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KillSwitchChord {
    pub modifiers: ModifierMask,
    pub key: &'static str,
}

impl KillSwitchChord {
    /// Parse a human-written chord such as `"Ctrl+Alt+X"`, `"cmd+option+x"`,
    /// or `"Control + Shift + Backspace"`.
    pub fn parse(raw: &str) -> Result<Self, CopilotContractError> {
        let mut modifiers = ModifierMask::NONE;
        let mut key: Option<&'static str> = None;

        for part in raw.split('+') {
            let token = part.trim().to_ascii_lowercase();
            if token.is_empty() {
                return Err(CopilotContractError::new(
                    "kill_switch",
                    "kill-switch binding contains an empty token",
                ));
            }
            match token.as_str() {
                "ctrl" | "control" => modifiers |= ModifierMask::CTRL,
                "alt" | "option" | "opt" => modifiers |= ModifierMask::ALT,
                "shift" => modifiers |= ModifierMask::SHIFT,
                "cmd" | "command" | "meta" | "super" | "win" => modifiers |= ModifierMask::CMD,
                other => {
                    let Some(canon) = canonical_key_name(other) else {
                        return Err(CopilotContractError::new(
                            "kill_switch",
                            format!("unsupported kill-switch key token '{other}'"),
                        ));
                    };
                    if key.is_some() {
                        return Err(CopilotContractError::new(
                            "kill_switch",
                            "kill-switch binding must specify exactly one non-modifier key",
                        ));
                    }
                    key = Some(canon);
                }
            }
        }

        if modifiers.is_empty() {
            return Err(CopilotContractError::new(
                "kill_switch",
                "kill-switch binding must include at least one modifier key",
            ));
        }
        let Some(key) = key else {
            return Err(CopilotContractError::new(
                "kill_switch",
                "kill-switch binding must include a primary key",
            ));
        };
        Ok(Self { modifiers, key })
    }

    /// True if this chord is `Ctrl+Shift+Esc` (forbidden on Windows per
    /// ADR-003 because it collides with Task Manager).
    pub fn is_windows_task_manager_chord(&self) -> bool {
        self.modifiers == (ModifierMask::CTRL | ModifierMask::SHIFT) && self.key == "esc"
    }

    /// Parse a binding with platform-specific ADR-003 enforcement.
    pub fn parse_for_platform(raw: &str, platform: Platform) -> Result<Self, CopilotContractError> {
        let chord = Self::parse(raw)?;
        if platform == Platform::Windows && chord.is_windows_task_manager_chord() {
            return Err(CopilotContractError::new(
                "kill_switch.windows",
                "ctrl+shift+esc is forbidden on Windows (Task Manager collision, ADR-003)",
            ));
        }
        Ok(chord)
    }

    /// Return the ADR-003 locked default chord for `platform`.
    pub fn default_for_platform(platform: Platform) -> Self {
        let raw = match platform {
            Platform::Windows => DEFAULT_KILL_SWITCH_WINDOWS,
            Platform::Macos => DEFAULT_KILL_SWITCH_MACOS,
            Platform::Linux => DEFAULT_KILL_SWITCH_LINUX,
        };
        Self::parse_for_platform(raw, platform).expect("ADR-003 default kill-switch must be valid")
    }

    /// Allocation-free match check safe to run inside OS input hook callbacks.
    pub fn matches(&self, modifiers: ModifierMask, key_name: &str) -> bool {
        self.modifiers == modifiers && self.key.eq_ignore_ascii_case(key_name)
    }
}

/// Validated matcher wrapping a [`KillSwitchChord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KillSwitchMatcher {
    chord: KillSwitchChord,
}

impl KillSwitchMatcher {
    pub const fn new(chord: KillSwitchChord) -> Self {
        Self { chord }
    }

    pub fn from_binding(raw: &str, platform: Platform) -> Result<Self, CopilotContractError> {
        Ok(Self {
            chord: KillSwitchChord::parse_for_platform(raw, platform)?,
        })
    }

    pub fn from_config(
        config: &UserTakeoverConfig,
        platform: Platform,
    ) -> Result<Self, CopilotContractError> {
        config.validate()?;
        let raw = match platform {
            Platform::Windows => config.kill_switch.windows.as_str(),
            Platform::Macos => config.kill_switch.macos.as_str(),
            Platform::Linux => config.kill_switch.linux.as_str(),
        };
        Self::from_binding(raw, platform)
    }

    pub const fn chord(&self) -> KillSwitchChord {
        self.chord
    }

    /// Allocation-free match check safe for `< 50 us` OS hook callbacks.
    pub fn matches(&self, modifiers: ModifierMask, key_name: &str) -> bool {
        self.chord.matches(modifiers, key_name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ArbiterPhase {
    Active,
    ReviewPause { hud_bounds: Option<HudBounds> },
    PausedByUser,
}

/// State machine arbitrating between agent actuation and real human input:
/// `Active` <-> `ReviewPause { hud_bounds }` <-> `PausedByUser`.
#[derive(Debug, Clone)]
pub struct TakeoverArbiter {
    config: UserTakeoverConfig,
    phase: ArbiterPhase,
    pointer_anchor: Option<(f64, f64)>,
}

impl TakeoverArbiter {
    pub fn new(config: UserTakeoverConfig) -> Result<Self, CopilotContractError> {
        config.validate()?;
        Ok(Self {
            config,
            phase: ArbiterPhase::Active,
            pointer_anchor: None,
        })
    }

    pub fn with_defaults() -> Self {
        Self::new(UserTakeoverConfig::default()).expect("default UserTakeoverConfig must be valid")
    }

    pub fn config(&self) -> &UserTakeoverConfig {
        &self.config
    }

    pub fn state(&self) -> SessionArbitrationState {
        match self.phase {
            ArbiterPhase::Active => SessionArbitrationState::Active,
            ArbiterPhase::ReviewPause { .. } => SessionArbitrationState::ReviewPause,
            ArbiterPhase::PausedByUser => SessionArbitrationState::PausedByUser,
        }
    }

    /// Enter `ReviewPause` with optional HUD geometry for HUD-Aware Arbitration.
    pub fn enter_review_pause(&mut self, hud_bounds: Option<HudBounds>) {
        self.phase = ArbiterPhase::ReviewPause { hud_bounds };
        self.pointer_anchor = None;
    }

    /// Refresh HUD bounds while staying in `ReviewPause`.
    pub fn update_review_hud_bounds(&mut self, hud_bounds: Option<HudBounds>) {
        if let ArbiterPhase::ReviewPause { hud_bounds: slot } = &mut self.phase {
            *slot = hud_bounds;
        }
    }

    /// Return from `ReviewPause` to `Active` (for example after user clicks Confirm).
    pub fn exit_review_pause(&mut self) {
        if matches!(self.phase, ArbiterPhase::ReviewPause { .. }) {
            self.phase = ArbiterPhase::Active;
            self.pointer_anchor = None;
        }
    }

    /// Resume an agent session after user takeover / live steering without
    /// destroying the session.
    pub fn resume(&mut self) {
        self.phase = ArbiterPhase::Active;
        self.pointer_anchor = None;
    }

    /// Clear the accumulated pointer-motion anchor (for example after an agent
    /// turn completes cleanly).
    pub fn reset_pointer_anchor(&mut self) {
        self.pointer_anchor = None;
    }

    fn pause_and_yield_record(
        &mut self,
        reason: TakeoverReason,
        trigger: TakeoverTrigger,
        event_monotonic_us: u64,
        now_monotonic_us: u64,
    ) -> TakeoverYield {
        self.phase = ArbiterPhase::PausedByUser;
        self.pointer_anchor = None;
        TakeoverYield {
            reason,
            trigger,
            session_state: SessionArbitrationState::PausedByUser,
            event_monotonic_us,
            takeover_latency_us: now_monotonic_us.saturating_sub(event_monotonic_us),
        }
    }

    fn pause_and_yield(
        &mut self,
        reason: TakeoverReason,
        trigger: TakeoverTrigger,
        event_monotonic_us: u64,
        now_monotonic_us: u64,
    ) -> ArbitrationDecision {
        ArbitrationDecision::Yield(self.pause_and_yield_record(
            reason,
            trigger,
            event_monotonic_us,
            now_monotonic_us,
        ))
    }

    /// Evaluate one [`HumanInputEvent`] during a `ReviewPause` confirmation
    /// gate using full button-aware [`ReviewHudGeometry`] (FF-5).
    pub fn evaluate_review_input(
        &mut self,
        event: HumanInputEvent,
        geometry: Option<ReviewHudGeometry>,
        now_monotonic_us: u64,
    ) -> ReviewInputOutcome {
        let geometry = geometry.filter(ReviewHudGeometry::is_valid);
        if matches!(self.phase, ArbiterPhase::ReviewPause { .. }) {
            self.update_review_hud_bounds(geometry.map(|g| g.hud));
        }
        if matches!(self.phase, ArbiterPhase::PausedByUser) {
            return ReviewInputOutcome::Ignore;
        }

        match event {
            HumanInputEvent::KillSwitch { monotonic_us } => {
                ReviewInputOutcome::ExternalTakeover(self.pause_and_yield_record(
                    TakeoverReason::ExternalTakeover,
                    TakeoverTrigger::KillSwitch,
                    monotonic_us,
                    now_monotonic_us,
                ))
            }
            HumanInputEvent::KeyDown { monotonic_us } => {
                ReviewInputOutcome::ExternalTakeover(self.pause_and_yield_record(
                    TakeoverReason::ExternalTakeover,
                    TakeoverTrigger::KeyDown,
                    monotonic_us,
                    now_monotonic_us,
                ))
            }
            HumanInputEvent::PointerMove { x, y, monotonic_us } => {
                if !x.is_finite() || !y.is_finite() {
                    return ReviewInputOutcome::Ignore;
                }
                if self.config.hud_exempt_during_review
                    && geometry.is_some_and(|g| g.hud.contains(x, y))
                {
                    self.pointer_anchor = None;
                    return ReviewInputOutcome::ExemptHudInteraction;
                }
                match self.evaluate_pointer_move(
                    x,
                    y,
                    TakeoverReason::ExternalTakeover,
                    monotonic_us,
                    now_monotonic_us,
                ) {
                    ArbitrationDecision::Yield(yield_ev) => {
                        ReviewInputOutcome::ExternalTakeover(yield_ev)
                    }
                    ArbitrationDecision::Ignore | ArbitrationDecision::ExemptHudInteraction => {
                        ReviewInputOutcome::Ignore
                    }
                }
            }
            HumanInputEvent::PointerButton { x, y, monotonic_us } => match geometry {
                Some(g) => match g.hit_test(x, y) {
                    ReviewHudHit::ConfirmButton => ReviewInputOutcome::ConfirmClick,
                    ReviewHudHit::RejectButton => ReviewInputOutcome::RejectClick,
                    ReviewHudHit::HudBody => ReviewInputOutcome::ExemptHudInteraction,
                    ReviewHudHit::Outside => {
                        ReviewInputOutcome::ExternalTakeover(self.pause_and_yield_record(
                            TakeoverReason::ExternalTakeover,
                            TakeoverTrigger::PointerButton,
                            monotonic_us,
                            now_monotonic_us,
                        ))
                    }
                },
                // Fail closed when HUD geometry is absent or invalid.
                None => ReviewInputOutcome::ExternalTakeover(self.pause_and_yield_record(
                    TakeoverReason::ExternalTakeover,
                    TakeoverTrigger::PointerButton,
                    monotonic_us,
                    now_monotonic_us,
                )),
            },
        }
    }

    fn evaluate_pointer_move(
        &mut self,
        x: f64,
        y: f64,
        reason: TakeoverReason,
        event_monotonic_us: u64,
        now_monotonic_us: u64,
    ) -> ArbitrationDecision {
        if !x.is_finite() || !y.is_finite() {
            return ArbitrationDecision::Ignore;
        }
        match self.pointer_anchor {
            None => {
                self.pointer_anchor = Some((x, y));
                ArbitrationDecision::Ignore
            }
            Some((ax, ay)) => {
                let distance = (x - ax).hypot(y - ay);
                if distance >= f64::from(self.config.mouse_threshold_px) {
                    self.pause_and_yield(
                        reason,
                        TakeoverTrigger::PointerMove,
                        event_monotonic_us,
                        now_monotonic_us,
                    )
                } else {
                    ArbitrationDecision::Ignore
                }
            }
        }
    }

    /// Arbitrate one [`HumanInputEvent`] sampled at `now_monotonic_us`.
    pub fn evaluate(
        &mut self,
        event: HumanInputEvent,
        now_monotonic_us: u64,
    ) -> ArbitrationDecision {
        match self.phase {
            ArbiterPhase::PausedByUser => ArbitrationDecision::Ignore,
            ArbiterPhase::Active => match event {
                HumanInputEvent::KillSwitch { monotonic_us } => self.pause_and_yield(
                    TakeoverReason::UserTakeover,
                    TakeoverTrigger::KillSwitch,
                    monotonic_us,
                    now_monotonic_us,
                ),
                _ if !self.config.auto_yield => ArbitrationDecision::Ignore,
                HumanInputEvent::PointerButton { monotonic_us, .. } => self.pause_and_yield(
                    TakeoverReason::UserTakeover,
                    TakeoverTrigger::PointerButton,
                    monotonic_us,
                    now_monotonic_us,
                ),
                HumanInputEvent::KeyDown { monotonic_us } => self.pause_and_yield(
                    TakeoverReason::UserTakeover,
                    TakeoverTrigger::KeyDown,
                    monotonic_us,
                    now_monotonic_us,
                ),
                HumanInputEvent::PointerMove { x, y, monotonic_us } => self.evaluate_pointer_move(
                    x,
                    y,
                    TakeoverReason::UserTakeover,
                    monotonic_us,
                    now_monotonic_us,
                ),
            },
            ArbiterPhase::ReviewPause { hud_bounds } => match event {
                HumanInputEvent::KillSwitch { monotonic_us } => self.pause_and_yield(
                    TakeoverReason::ExternalTakeover,
                    TakeoverTrigger::KillSwitch,
                    monotonic_us,
                    now_monotonic_us,
                ),
                HumanInputEvent::PointerMove { x, y, monotonic_us } => {
                    if !x.is_finite() || !y.is_finite() {
                        return ArbitrationDecision::Ignore;
                    }
                    if self.config.hud_exempt_during_review
                        && hud_bounds.is_some_and(|bounds| bounds.contains(x, y))
                    {
                        self.pointer_anchor = None;
                        return ArbitrationDecision::ExemptHudInteraction;
                    }
                    if !self.config.auto_yield {
                        return ArbitrationDecision::Ignore;
                    }
                    self.evaluate_pointer_move(
                        x,
                        y,
                        TakeoverReason::ExternalTakeover,
                        monotonic_us,
                        now_monotonic_us,
                    )
                }
                HumanInputEvent::PointerButton { x, y, monotonic_us } => {
                    if self.config.hud_exempt_during_review
                        && hud_bounds.is_some_and(|bounds| bounds.contains(x, y))
                    {
                        return ArbitrationDecision::ExemptHudInteraction;
                    }
                    if !self.config.auto_yield {
                        return ArbitrationDecision::Ignore;
                    }
                    self.pause_and_yield(
                        TakeoverReason::ExternalTakeover,
                        TakeoverTrigger::PointerButton,
                        monotonic_us,
                        now_monotonic_us,
                    )
                }
                HumanInputEvent::KeyDown { monotonic_us } => {
                    if !self.config.auto_yield {
                        return ArbitrationDecision::Ignore;
                    }
                    self.pause_and_yield(
                        TakeoverReason::ExternalTakeover,
                        TakeoverTrigger::KeyDown,
                        monotonic_us,
                        now_monotonic_us,
                    )
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouse_threshold_ignores_sub_8px_jitter_and_yields_at_8px() {
        let mut arbiter = TakeoverArbiter::with_defaults();
        assert_eq!(arbiter.state(), SessionArbitrationState::Active);

        // First move sets the anchor without yielding.
        assert_eq!(
            arbiter.evaluate(
                HumanInputEvent::PointerMove {
                    x: 100.0,
                    y: 200.0,
                    monotonic_us: 1_000,
                },
                1_100,
            ),
            ArbitrationDecision::Ignore
        );

        // 7.9 px displacement stays below the 8 px threshold.
        assert_eq!(
            arbiter.evaluate(
                HumanInputEvent::PointerMove {
                    x: 107.9,
                    y: 200.0,
                    monotonic_us: 2_000,
                },
                2_250,
            ),
            ArbitrationDecision::Ignore
        );
        assert_eq!(arbiter.state(), SessionArbitrationState::Active);

        // Exactly 8.0 px yields immediately with exact latency.
        let decision = arbiter.evaluate(
            HumanInputEvent::PointerMove {
                x: 108.0,
                y: 200.0,
                monotonic_us: 3_000,
            },
            3_420,
        );
        assert_eq!(
            decision,
            ArbitrationDecision::Yield(TakeoverYield {
                reason: TakeoverReason::UserTakeover,
                trigger: TakeoverTrigger::PointerMove,
                session_state: SessionArbitrationState::PausedByUser,
                event_monotonic_us: 3_000,
                takeover_latency_us: 420,
            })
        );
        assert_eq!(arbiter.state(), SessionArbitrationState::PausedByUser);
    }

    #[test]
    fn hud_aware_arbitration_exempts_review_hud_and_catches_external_takeover() {
        let mut arbiter = TakeoverArbiter::with_defaults();
        let hud = HudBounds::from_array([400.0, 300.0, 300.0, 120.0]).unwrap();
        arbiter.enter_review_pause(Some(hud));
        assert_eq!(arbiter.state(), SessionArbitrationState::ReviewPause);

        // Moving 50 px inside the HUD and clicking Confirm never yields.
        assert_eq!(
            arbiter.evaluate(
                HumanInputEvent::PointerMove {
                    x: 420.0,
                    y: 340.0,
                    monotonic_us: 10_000,
                },
                10_050,
            ),
            ArbitrationDecision::ExemptHudInteraction
        );
        assert_eq!(
            arbiter.evaluate(
                HumanInputEvent::PointerMove {
                    x: 470.0,
                    y: 340.0,
                    monotonic_us: 11_000,
                },
                11_050,
            ),
            ArbitrationDecision::ExemptHudInteraction
        );
        assert_eq!(
            arbiter.evaluate(
                HumanInputEvent::PointerButton {
                    x: 470.0,
                    y: 340.0,
                    monotonic_us: 12_000,
                },
                12_050,
            ),
            ArbitrationDecision::ExemptHudInteraction
        );
        assert_eq!(arbiter.state(), SessionArbitrationState::ReviewPause);

        // Clicking outside the HUD triggers ExternalTakeover.
        let outside = arbiter.evaluate(
            HumanInputEvent::PointerButton {
                x: 100.0,
                y: 100.0,
                monotonic_us: 13_000,
            },
            13_200,
        );
        assert_eq!(
            outside,
            ArbitrationDecision::Yield(TakeoverYield {
                reason: TakeoverReason::ExternalTakeover,
                trigger: TakeoverTrigger::PointerButton,
                session_state: SessionArbitrationState::PausedByUser,
                event_monotonic_us: 13_000,
                takeover_latency_us: 200,
            })
        );

        // Kill-Switch ALWAYS overrides ReviewPause even with valid HUD bounds.
        arbiter.resume();
        arbiter.enter_review_pause(Some(hud));
        let kill = arbiter.evaluate(
            HumanInputEvent::KillSwitch {
                monotonic_us: 20_000,
            },
            20_080,
        );
        assert_eq!(
            kill,
            ArbitrationDecision::Yield(TakeoverYield {
                reason: TakeoverReason::ExternalTakeover,
                trigger: TakeoverTrigger::KillSwitch,
                session_state: SessionArbitrationState::PausedByUser,
                event_monotonic_us: 20_000,
                takeover_latency_us: 80,
            })
        );
    }

    #[test]
    fn kill_switch_matcher_normalizes_aliases_and_blocks_adr003_windows_collision() {
        let win_default = KillSwitchMatcher::from_config(
            &UserTakeoverConfig::default(),
            Platform::Windows,
        )
        .unwrap();
        assert!(win_default.matches(ModifierMask::CTRL | ModifierMask::ALT, "x"));
        assert!(win_default.matches(ModifierMask::CTRL | ModifierMask::ALT, "X"));
        assert!(!win_default.matches(ModifierMask::CTRL, "x"));

        let mac_default =
            KillSwitchMatcher::from_config(&UserTakeoverConfig::default(), Platform::Macos)
                .unwrap();
        assert!(mac_default.matches(ModifierMask::CMD | ModifierMask::ALT, "x"));

        let linux_default =
            KillSwitchMatcher::from_config(&UserTakeoverConfig::default(), Platform::Linux)
                .unwrap();
        assert!(linux_default.matches(ModifierMask::CTRL | ModifierMask::ALT, "x"));

        let alias = KillSwitchMatcher::from_binding("Control + Option + X", Platform::Windows)
            .unwrap();
        assert_eq!(alias.chord(), win_default.chord());

        // ADR-003 forbids Ctrl+Shift+Esc on Windows regardless of spelling, case, or order.
        for bad in [
            "Ctrl+Shift+Esc",
            "Shift+Ctrl+Escape",
            "  control + SHIFT + escape ",
        ] {
            assert!(
                KillSwitchMatcher::from_binding(bad, Platform::Windows).is_err(),
                "{bad} must be rejected on Windows"
            );
        }
        // Alternative remapped Windows binding is allowed.
        let remap =
            KillSwitchMatcher::from_binding("Ctrl+Shift+Backspace", Platform::Windows).unwrap();
        assert!(remap.matches(ModifierMask::CTRL | ModifierMask::SHIFT, "backspace"));
    }

    #[test]
    fn active_paused_resume_lifecycle_preserves_session_and_honors_kill_switch_with_auto_yield_off()
    {
        let mut arbiter = TakeoverArbiter::new(UserTakeoverConfig {
            auto_yield: false,
            ..UserTakeoverConfig::default()
        })
        .unwrap();

        // With auto_yield disabled, ordinary keys do not yield, but KillSwitch always does.
        assert_eq!(
            arbiter.evaluate(
                HumanInputEvent::KeyDown {
                    monotonic_us: 1_000,
                },
                1_010,
            ),
            ArbitrationDecision::Ignore
        );
        let killed = arbiter.evaluate(
            HumanInputEvent::KillSwitch {
                monotonic_us: 2_000,
            },
            2_050,
        );
        assert!(matches!(
            killed,
            ArbitrationDecision::Yield(TakeoverYield {
                trigger: TakeoverTrigger::KillSwitch,
                ..
            })
        ));
        assert_eq!(arbiter.state(), SessionArbitrationState::PausedByUser);

        // Further events while paused are ignored until explicit resume().
        assert_eq!(
            arbiter.evaluate(
                HumanInputEvent::KillSwitch {
                    monotonic_us: 3_000,
                },
                3_010,
            ),
            ArbitrationDecision::Ignore
        );

        arbiter.resume();
        assert_eq!(arbiter.state(), SessionArbitrationState::Active);
        assert!(matches!(
            arbiter.evaluate(
                HumanInputEvent::KillSwitch {
                    monotonic_us: 4_000,
                },
                4_025,
            ),
            ArbitrationDecision::Yield(TakeoverYield {
                takeover_latency_us: 25,
                ..
            })
        ));

        // Capability strings and HudBounds validation.
        assert_eq!(TakeoverHookCapability::EventDriven.as_str(), "event_driven");
        assert_eq!(
            TakeoverHookCapability::PollingFallback { interval_ms: 10 }.as_str(),
            "polling_fallback"
        );
        assert_eq!(
            TakeoverHookCapability::Unavailable { reason: "wayland" }.as_str(),
            "unavailable"
        );
        assert!(HudBounds::from_array([f64::NAN, 0.0, 10.0, 10.0]).is_none());
        assert!(HudBounds::from_array([0.0, 0.0, 0.0, 10.0]).is_none());
    }

    fn sample_review_geometry() -> ReviewHudGeometry {
        ReviewHudGeometry {
            hud: HudBounds {
                x: 400.0,
                y: 200.0,
                width: 320.0,
                height: 140.0,
            },
            confirm_button: HudBounds {
                x: 420.0,
                y: 290.0,
                width: 100.0,
                height: 36.0,
            },
            reject_button: HudBounds {
                x: 540.0,
                y: 290.0,
                width: 100.0,
                height: 36.0,
            },
        }
    }

    #[test]
    fn review_hud_geometry_validation_hit_test_and_atomic_seqlock() {
        let geom = sample_review_geometry();
        assert!(geom.is_valid());
        assert_eq!(geom.hit_test(450.0, 305.0), ReviewHudHit::ConfirmButton);
        assert_eq!(geom.hit_test(580.0, 305.0), ReviewHudHit::RejectButton);
        assert_eq!(geom.hit_test(410.0, 220.0), ReviewHudHit::HudBody);
        assert_eq!(geom.hit_test(100.0, 100.0), ReviewHudHit::Outside);
        assert_eq!(geom.hit_test(f64::NAN, 220.0), ReviewHudHit::Outside);

        // Button spilling outside HUD fails validation.
        let invalid = ReviewHudGeometry {
            reject_button: HudBounds {
                x: 700.0,
                y: 290.0,
                width: 100.0,
                height: 36.0,
            },
            ..geom
        };
        assert!(!invalid.is_valid());
        assert_eq!(invalid.hit_test(450.0, 305.0), ReviewHudHit::Outside);

        // Independent seqlock instance stores, loads, rejects invalid geometry, and clears.
        let slot = AtomicReviewHudGeometry::new();
        assert_eq!(slot.load(), None);
        slot.store(Some(geom));
        assert_eq!(slot.load(), Some(geom));
        slot.store(Some(invalid));
        assert_eq!(slot.load(), None);
        slot.store(Some(geom));
        assert_eq!(slot.load(), Some(geom));
        slot.store(None);
        assert_eq!(slot.load(), None);
    }

    #[test]
    fn ff5_evaluate_review_input_handles_all_five_arbitration_branches() {
        let geom = sample_review_geometry();
        let mut arbiter = TakeoverArbiter::with_defaults();
        arbiter.enter_review_pause(Some(geom.hud));

        // 1. Moving 60 px inside HUD -> ExemptHudInteraction (0% user_takeover).
        assert_eq!(
            arbiter.evaluate_review_input(
                HumanInputEvent::PointerMove {
                    x: 415.0,
                    y: 240.0,
                    monotonic_us: 1_000,
                },
                Some(geom),
                1_010,
            ),
            ReviewInputOutcome::ExemptHudInteraction
        );
        assert_eq!(
            arbiter.evaluate_review_input(
                HumanInputEvent::PointerMove {
                    x: 475.0,
                    y: 240.0,
                    monotonic_us: 1_500,
                },
                Some(geom),
                1_510,
            ),
            ReviewInputOutcome::ExemptHudInteraction
        );
        assert_eq!(arbiter.state(), SessionArbitrationState::ReviewPause);

        // 2. Clicking inert HUD body -> ExemptHudInteraction (stays ReviewPause).
        assert_eq!(
            arbiter.evaluate_review_input(
                HumanInputEvent::PointerButton {
                    x: 410.0,
                    y: 220.0,
                    monotonic_us: 2_000,
                },
                Some(geom),
                2_010,
            ),
            ReviewInputOutcome::ExemptHudInteraction
        );
        assert_eq!(arbiter.state(), SessionArbitrationState::ReviewPause);

        // 3. Clicking Confirm -> ConfirmClick (no takeover, does not pause).
        assert_eq!(
            arbiter.evaluate_review_input(
                HumanInputEvent::PointerButton {
                    x: 460.0,
                    y: 308.0,
                    monotonic_us: 2_500,
                },
                Some(geom),
                2_510,
            ),
            ReviewInputOutcome::ConfirmClick
        );
        assert_eq!(arbiter.state(), SessionArbitrationState::ReviewPause);

        // 4. Clicking Reject -> RejectClick.
        assert_eq!(
            arbiter.evaluate_review_input(
                HumanInputEvent::PointerButton {
                    x: 590.0,
                    y: 308.0,
                    monotonic_us: 3_000,
                },
                Some(geom),
                3_010,
            ),
            ReviewInputOutcome::RejectClick
        );
        assert_eq!(arbiter.state(), SessionArbitrationState::ReviewPause);

        // 5a. Clicking outside HUD -> ExternalTakeover & PausedByUser.
        let outside_click = arbiter.evaluate_review_input(
            HumanInputEvent::PointerButton {
                x: 50.0,
                y: 50.0,
                monotonic_us: 3_500,
            },
            Some(geom),
            3_620,
        );
        assert_eq!(
            outside_click,
            ReviewInputOutcome::ExternalTakeover(TakeoverYield {
                reason: TakeoverReason::ExternalTakeover,
                trigger: TakeoverTrigger::PointerButton,
                session_state: SessionArbitrationState::PausedByUser,
                event_monotonic_us: 3_500,
                takeover_latency_us: 120,
            })
        );
        assert_eq!(arbiter.state(), SessionArbitrationState::PausedByUser);

        // 5b. PointerMove outside HUD >= 8 px -> ExternalTakeover (below 8 px -> Ignore).
        arbiter.resume();
        arbiter.enter_review_pause(Some(geom.hud));
        assert_eq!(
            arbiter.evaluate_review_input(
                HumanInputEvent::PointerMove {
                    x: 100.0,
                    y: 100.0,
                    monotonic_us: 4_000,
                },
                Some(geom),
                4_010,
            ),
            ReviewInputOutcome::Ignore
        );
        assert_eq!(
            arbiter.evaluate_review_input(
                HumanInputEvent::PointerMove {
                    x: 105.0,
                    y: 100.0,
                    monotonic_us: 4_100,
                },
                Some(geom),
                4_110,
            ),
            ReviewInputOutcome::Ignore
        );
        assert!(matches!(
            arbiter.evaluate_review_input(
                HumanInputEvent::PointerMove {
                    x: 108.0,
                    y: 100.0,
                    monotonic_us: 4_200,
                },
                Some(geom),
                4_250,
            ),
            ReviewInputOutcome::ExternalTakeover(TakeoverYield {
                trigger: TakeoverTrigger::PointerMove,
                ..
            })
        ));

        // 5c. KeyDown -> ExternalTakeover.
        arbiter.resume();
        arbiter.enter_review_pause(Some(geom.hud));
        assert!(matches!(
            arbiter.evaluate_review_input(
                HumanInputEvent::KeyDown {
                    monotonic_us: 5_000,
                },
                Some(geom),
                5_040,
            ),
            ReviewInputOutcome::ExternalTakeover(TakeoverYield {
                trigger: TakeoverTrigger::KeyDown,
                ..
            })
        ));

        // 5d. KillSwitch -> ExternalTakeover.
        arbiter.resume();
        arbiter.enter_review_pause(Some(geom.hud));
        assert!(matches!(
            arbiter.evaluate_review_input(
                HumanInputEvent::KillSwitch {
                    monotonic_us: 6_000,
                },
                Some(geom),
                6_030,
            ),
            ReviewInputOutcome::ExternalTakeover(TakeoverYield {
                trigger: TakeoverTrigger::KillSwitch,
                ..
            })
        ));

        // 5e. Missing geometry fails closed on PointerButton.
        arbiter.resume();
        arbiter.enter_review_pause(None);
        assert!(matches!(
            arbiter.evaluate_review_input(
                HumanInputEvent::PointerButton {
                    x: 460.0,
                    y: 308.0,
                    monotonic_us: 7_000,
                },
                None,
                7_020,
            ),
            ReviewInputOutcome::ExternalTakeover(TakeoverYield {
                trigger: TakeoverTrigger::PointerButton,
                ..
            })
        ));
    }
}
