// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Low-level macOS human-input takeover hook (`CGEventTap` at the HID tap,
//! with a graceful 10 ms `hid_activity` polling fallback when Accessibility /
//! Input Monitoring permission is unavailable).
//!
//! Only started explicitly when `--profile copilot` is active. The callback
//! runs lock-free in `< 50 us`, ignores every event carrying
//! [`AGENT_EVENT_SOURCE_USER_DATA`], re-enables itself immediately on
//! `kCGEventTapDisabledByTimeout`, and swallows the configured
//! [`KillSwitchChord`] (returning `NULL`) so the hotkey never leaks into the
//! active app.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use core_graphics::event::EventField;
use core_graphics::geometry::CGPoint;
use cua_driver_core::user_takeover::{
    active_review_hud_geometry, monotonic_now_us, HumanInputEvent, KillSwitchChord,
    KillSwitchMatcher, ModifierMask, ReviewHudGeometry, TakeoverHookCapability,
};

pub use crate::input::source::AGENT_EVENT_SOURCE_USER_DATA;

const K_CG_HID_EVENT_TAP: u32 = 0;
const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
const K_CG_EVENT_TAP_OPTION_DEFAULT: u32 = 0;

const EVENT_LEFT_MOUSE_DOWN: u32 = 1;
const EVENT_LEFT_MOUSE_UP: u32 = 2;
const EVENT_RIGHT_MOUSE_DOWN: u32 = 3;
const EVENT_RIGHT_MOUSE_UP: u32 = 4;
const EVENT_MOUSE_MOVED: u32 = 5;
const EVENT_LEFT_MOUSE_DRAGGED: u32 = 6;
const EVENT_RIGHT_MOUSE_DRAGGED: u32 = 7;
const EVENT_KEY_DOWN: u32 = 10;
const EVENT_OTHER_MOUSE_DOWN: u32 = 25;
const EVENT_OTHER_MOUSE_UP: u32 = 26;
const EVENT_OTHER_MOUSE_DRAGGED: u32 = 27;

const TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
const TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;

const FLAG_MASK_SHIFT: u64 = 0x0002_0000;
const FLAG_MASK_CONTROL: u64 = 0x0004_0000;
const FLAG_MASK_ALTERNATE: u64 = 0x0008_0000;
const FLAG_MASK_COMMAND: u64 = 0x0010_0000;

const POLL_FALLBACK_INTERVAL_MS: u64 = 10;

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn CGEventTapCreate(
        tap: u32,
        place: u32,
        options: u32,
        events_of_interest: u64,
        callback: extern "C" fn(*mut c_void, u32, *mut c_void, *mut c_void) -> *mut c_void,
        user_info: *mut c_void,
    ) -> *mut c_void;
    fn CGEventTapEnable(tap: *mut c_void, enable: bool);
    fn CGEventGetIntegerValueField(event: *mut c_void, field: u32) -> i64;
    fn CGEventGetFlags(event: *mut c_void) -> u64;
    fn CGEventGetLocation(event: *mut c_void) -> CGPoint;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFMachPortCreateRunLoopSource(
        allocator: *const c_void,
        port: *mut c_void,
        order: isize,
    ) -> *mut c_void;
    fn CFMachPortInvalidate(port: *mut c_void);
    fn CFRunLoopGetCurrent() -> *mut c_void;
    fn CFRunLoopAddSource(rl: *mut c_void, source: *mut c_void, mode: *const c_void);
    fn CFRunLoopRemoveSource(rl: *mut c_void, source: *mut c_void, mode: *const c_void);
    fn CFRunLoopSourceInvalidate(source: *mut c_void);
    fn CFRunLoopRunInMode(mode: *const c_void, seconds: f64, return_after_source: u8) -> i32;
    fn CFRelease(cf: *const c_void);
    static kCFRunLoopDefaultMode: *const c_void;
}

/// Pure filter deciding whether a `CGEvent` originated from Cua Driver.
pub const fn is_agent_cgevent(user_data: i64) -> bool {
    user_data == AGENT_EVENT_SOURCE_USER_DATA
}

/// Pure hit test deciding whether a pointer click at `(x, y)` landed inside
/// the active `ReviewPause` HUD and must be swallowed instead of passing
/// through to the underlying desktop application.
pub fn should_swallow_review_click(
    x: f64,
    y: f64,
    geometry: Option<ReviewHudGeometry>,
) -> bool {
    geometry.is_some_and(|g| g.is_valid() && g.hud.contains(x, y))
}

/// Convert raw `CGEventFlags` bitmask into a platform-neutral [`ModifierMask`].
pub const fn cg_flags_to_modifiers(flags: u64) -> ModifierMask {
    let mut mask = ModifierMask::NONE;
    if (flags & FLAG_MASK_CONTROL) != 0 {
        mask = mask.union(ModifierMask::CTRL);
    }
    if (flags & FLAG_MASK_ALTERNATE) != 0 {
        mask = mask.union(ModifierMask::ALT);
    }
    if (flags & FLAG_MASK_SHIFT) != 0 {
        mask = mask.union(ModifierMask::SHIFT);
    }
    if (flags & FLAG_MASK_COMMAND) != 0 {
        mask = mask.union(ModifierMask::CMD);
    }
    mask
}

/// Map a macOS ANSI virtual keycode (`kCGKeyboardEventKeycode`) to its
/// canonical lowercase [`KillSwitchChord`] key name.
pub const fn keycode_to_key_name(keycode: u16) -> Option<&'static str> {
    match keycode {
        0x00 => Some("a"),
        0x0B => Some("b"),
        0x08 => Some("c"),
        0x02 => Some("d"),
        0x0E => Some("e"),
        0x03 => Some("f"),
        0x05 => Some("g"),
        0x04 => Some("h"),
        0x22 => Some("i"),
        0x26 => Some("j"),
        0x28 => Some("k"),
        0x25 => Some("l"),
        0x2E => Some("m"),
        0x2D => Some("n"),
        0x1F => Some("o"),
        0x23 => Some("p"),
        0x0C => Some("q"),
        0x0F => Some("r"),
        0x01 => Some("s"),
        0x11 => Some("t"),
        0x20 => Some("u"),
        0x09 => Some("v"),
        0x0D => Some("w"),
        0x07 => Some("x"),
        0x10 => Some("y"),
        0x06 => Some("z"),
        0x1D => Some("0"),
        0x12 => Some("1"),
        0x13 => Some("2"),
        0x14 => Some("3"),
        0x15 => Some("4"),
        0x17 => Some("5"),
        0x16 => Some("6"),
        0x1A => Some("7"),
        0x1C => Some("8"),
        0x19 => Some("9"),
        0x24 => Some("enter"),
        0x30 => Some("tab"),
        0x31 => Some("space"),
        0x33 => Some("backspace"),
        0x35 => Some("esc"),
        0x75 => Some("delete"),
        0x7A => Some("f1"),
        0x78 => Some("f2"),
        0x63 => Some("f3"),
        0x76 => Some("f4"),
        0x60 => Some("f5"),
        0x61 => Some("f6"),
        0x62 => Some("f7"),
        0x64 => Some("f8"),
        0x65 => Some("f9"),
        0x6D => Some("f10"),
        0x67 => Some("f11"),
        0x6F => Some("f12"),
        _ => None,
    }
}

struct TapContext {
    matcher: KillSwitchMatcher,
    tx: SyncSender<HumanInputEvent>,
    port: AtomicPtr<c_void>,
    swallowed_review_left_down: AtomicBool,
    swallowed_review_right_down: AtomicBool,
    swallowed_review_other_down: AtomicBool,
}

extern "C" fn on_hid_event(
    _proxy: *mut c_void,
    event_type: u32,
    event: *mut c_void,
    user_info: *mut c_void,
) -> *mut c_void {
    if user_info.is_null() {
        return event;
    }
    // SAFETY: `user_info` points to the heap-allocated `TapContext` freed on
    // the owning run-loop thread strictly after `CFMachPortInvalidate`.
    let ctx = unsafe { &*(user_info as *const TapContext) };

    if event_type == TAP_DISABLED_BY_TIMEOUT || event_type == TAP_DISABLED_BY_USER_INPUT {
        let port = ctx.port.load(Ordering::Acquire);
        if !port.is_null() {
            unsafe { CGEventTapEnable(port, true) };
        }
        return event;
    }

    if event.is_null() {
        return event;
    }

    let user_data = unsafe { CGEventGetIntegerValueField(event, EventField::EVENT_SOURCE_USER_DATA) };
    if is_agent_cgevent(user_data) {
        return event;
    }

    match event_type {
        EVENT_MOUSE_MOVED
        | EVENT_LEFT_MOUSE_DRAGGED
        | EVENT_RIGHT_MOUSE_DRAGGED
        | EVENT_OTHER_MOUSE_DRAGGED => {
            let loc = unsafe { CGEventGetLocation(event) };
            let _ = ctx.tx.try_send(HumanInputEvent::PointerMove {
                x: loc.x,
                y: loc.y,
                monotonic_us: monotonic_now_us(),
            });
        }
        EVENT_LEFT_MOUSE_DOWN | EVENT_RIGHT_MOUSE_DOWN | EVENT_OTHER_MOUSE_DOWN => {
            let loc = unsafe { CGEventGetLocation(event) };
            let _ = ctx.tx.try_send(HumanInputEvent::PointerButton {
                x: loc.x,
                y: loc.y,
                monotonic_us: monotonic_now_us(),
            });
            if should_swallow_review_click(loc.x, loc.y, active_review_hud_geometry()) {
                let flag = match event_type {
                    EVENT_LEFT_MOUSE_DOWN => &ctx.swallowed_review_left_down,
                    EVENT_RIGHT_MOUSE_DOWN => &ctx.swallowed_review_right_down,
                    _ => &ctx.swallowed_review_other_down,
                };
                flag.store(true, Ordering::Release);
                // Swallow the click so it never reaches the app beneath the
                // click-through `ReviewPause` HUD.
                return std::ptr::null_mut();
            }
        }
        EVENT_LEFT_MOUSE_UP | EVENT_RIGHT_MOUSE_UP | EVENT_OTHER_MOUSE_UP => {
            let flag = match event_type {
                EVENT_LEFT_MOUSE_UP => &ctx.swallowed_review_left_down,
                EVENT_RIGHT_MOUSE_UP => &ctx.swallowed_review_right_down,
                _ => &ctx.swallowed_review_other_down,
            };
            if flag.swap(false, Ordering::AcqRel) {
                // Swallow the matching mouse-up so the underlying app never
                // receives an orphan release event.
                return std::ptr::null_mut();
            }
        }
        EVENT_KEY_DOWN => {
            let keycode =
                unsafe { CGEventGetIntegerValueField(event, EventField::KEYBOARD_EVENT_KEYCODE) };
            let flags = unsafe { CGEventGetFlags(event) };
            if let Ok(code) = u16::try_from(keycode) {
                if let Some(key_name) = keycode_to_key_name(code) {
                    if ctx.matcher.matches(cg_flags_to_modifiers(flags), key_name) {
                        let _ = ctx.tx.try_send(HumanInputEvent::KillSwitch {
                            monotonic_us: monotonic_now_us(),
                        });
                        // Swallow the Global Kill-Switch chord so it never reaches the active app.
                        return std::ptr::null_mut();
                    }
                }
            }
            let _ = ctx.tx.try_send(HumanInputEvent::KeyDown {
                monotonic_us: monotonic_now_us(),
            });
        }
        _ => {}
    }

    event
}

/// Active handle owning either the `CGEventTap` run-loop thread or the 10 ms
/// `hid_activity` polling fallback thread.
pub struct TakeoverHookHandle {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Drop for TakeoverHookHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn start_polling_fallback(
    tx: SyncSender<HumanInputEvent>,
) -> (TakeoverHookCapability, Option<TakeoverHookHandle>) {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let interval = Duration::from_millis(POLL_FALLBACK_INTERVAL_MS);
    let fresh_window = Duration::from_millis(POLL_FALLBACK_INTERVAL_MS * 2);

    let spawned = std::thread::Builder::new()
        .name("cua-takeover-mac-poll".into())
        .spawn(move || {
            let mut prev_input: Option<Duration> = None;
            let mut prev_motion: Option<Duration> = None;
            while !stop_flag.load(Ordering::Acquire) {
                let activity = crate::hid_activity::user_activity();
                let now_us = monotonic_now_us();

                let new_input = activity.since_last_input.is_some_and(|since| {
                    since < fresh_window && prev_input.is_none_or(|prev| since < prev)
                });
                let new_motion = activity.since_pointer_motion.is_some_and(|since| {
                    since < fresh_window && prev_motion.is_none_or(|prev| since < prev)
                });

                if activity.button_held || new_input || new_motion {
                    // Without CGEventTap coordinates, signal a fresh human input pulse.
                    let _ = tx.try_send(HumanInputEvent::KeyDown {
                        monotonic_us: now_us,
                    });
                }

                prev_input = activity.since_last_input;
                prev_motion = activity.since_pointer_motion;
                std::thread::sleep(interval);
            }
        });

    match spawned {
        Ok(join) => (
            TakeoverHookCapability::PollingFallback {
                interval_ms: POLL_FALLBACK_INTERVAL_MS,
            },
            Some(TakeoverHookHandle {
                stop,
                join: Some(join),
            }),
        ),
        Err(_) => (
            TakeoverHookCapability::Unavailable {
                reason: "macos_takeover_thread_spawn_failed",
            },
            None,
        ),
    }
}

/// Start the macOS global HID takeover hook (`CGEventTap`). Falls back cleanly
/// to 10 ms `hid_activity` polling when `CGEventTapCreate` fails (for example
/// missing Accessibility / Input Monitoring permission).
pub fn start_takeover_hook(
    kill_switch: KillSwitchChord,
    tx: SyncSender<HumanInputEvent>,
) -> (TakeoverHookCapability, Option<TakeoverHookHandle>) {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let (ready_tx, ready_rx) = sync_channel::<bool>(1);
    let fallback_tx = tx.clone();

    let spawned = std::thread::Builder::new()
        .name("cua-takeover-mac".into())
        .spawn(move || unsafe {
            let ctx = Box::into_raw(Box::new(TapContext {
                matcher: KillSwitchMatcher::new(kill_switch),
                tx,
                port: AtomicPtr::new(std::ptr::null_mut()),
                swallowed_review_left_down: AtomicBool::new(false),
                swallowed_review_right_down: AtomicBool::new(false),
                swallowed_review_other_down: AtomicBool::new(false),
            }));
            let mask: u64 = (1u64 << EVENT_LEFT_MOUSE_DOWN)
                | (1u64 << EVENT_LEFT_MOUSE_UP)
                | (1u64 << EVENT_RIGHT_MOUSE_DOWN)
                | (1u64 << EVENT_RIGHT_MOUSE_UP)
                | (1u64 << EVENT_MOUSE_MOVED)
                | (1u64 << EVENT_LEFT_MOUSE_DRAGGED)
                | (1u64 << EVENT_RIGHT_MOUSE_DRAGGED)
                | (1u64 << EVENT_KEY_DOWN)
                | (1u64 << EVENT_OTHER_MOUSE_DOWN)
                | (1u64 << EVENT_OTHER_MOUSE_UP)
                | (1u64 << EVENT_OTHER_MOUSE_DRAGGED);

            let port = CGEventTapCreate(
                K_CG_HID_EVENT_TAP,
                K_CG_HEAD_INSERT_EVENT_TAP,
                K_CG_EVENT_TAP_OPTION_DEFAULT,
                mask,
                on_hid_event,
                ctx.cast(),
            );
            if port.is_null() {
                drop(Box::from_raw(ctx));
                let _ = ready_tx.send(false);
                return;
            }
            (&*ctx).port.store(port, Ordering::Release);

            let source = CFMachPortCreateRunLoopSource(std::ptr::null(), port, 0);
            if source.is_null() {
                CFMachPortInvalidate(port);
                CFRelease(port.cast());
                drop(Box::from_raw(ctx));
                let _ = ready_tx.send(false);
                return;
            }

            let run_loop = CFRunLoopGetCurrent();
            CFRunLoopAddSource(run_loop, source, kCFRunLoopDefaultMode);
            CGEventTapEnable(port, true);
            let _ = ready_tx.send(true);

            while !stop_flag.load(Ordering::Acquire) {
                CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.05, 0);
            }

            CFRunLoopRemoveSource(run_loop, source, kCFRunLoopDefaultMode);
            CFRunLoopSourceInvalidate(source);
            CFMachPortInvalidate(port);
            CFRelease(source.cast());
            CFRelease(port.cast());
            drop(Box::from_raw(ctx));
        });

    let Ok(join) = spawned else {
        return start_polling_fallback(fallback_tx);
    };

    match ready_rx.recv_timeout(Duration::from_secs(2)) {
        Ok(true) => (
            TakeoverHookCapability::EventDriven,
            Some(TakeoverHookHandle {
                stop,
                join: Some(join),
            }),
        ),
        Ok(false) => {
            let _ = join.join();
            start_polling_fallback(fallback_tx)
        }
        Err(_) => {
            stop.store(true, Ordering::Release);
            let _ = join.join();
            start_polling_fallback(fallback_tx)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cua_driver_contract::Platform;

    #[test]
    fn agent_cgevent_tag_and_macos_keycode_mapping_match_defaults() {
        assert!(is_agent_cgevent(AGENT_EVENT_SOURCE_USER_DATA));
        assert!(!is_agent_cgevent(0));
        assert!(!is_agent_cgevent(42));

        assert_eq!(keycode_to_key_name(0x00), Some("a"));
        assert_eq!(keycode_to_key_name(0x07), Some("x"));
        assert_eq!(keycode_to_key_name(0x35), Some("esc"));
        assert_eq!(keycode_to_key_name(0x33), Some("backspace"));
        assert_eq!(keycode_to_key_name(0xFFFF), None);

        let default_chord = KillSwitchChord::default_for_platform(Platform::Macos);
        let flags = FLAG_MASK_COMMAND | FLAG_MASK_ALTERNATE;
        assert!(default_chord.matches(
            cg_flags_to_modifiers(flags),
            keycode_to_key_name(0x07).unwrap()
        ));
        assert!(!default_chord.matches(
            cg_flags_to_modifiers(FLAG_MASK_CONTROL),
            keycode_to_key_name(0x07).unwrap()
        ));
    }

    #[test]
    fn should_swallow_review_click_matches_only_valid_hud_bounds() {
        use cua_driver_core::user_takeover::HudBounds;

        let geom = ReviewHudGeometry {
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
        };
        assert!(should_swallow_review_click(450.0, 305.0, Some(geom)));
        assert!(should_swallow_review_click(410.0, 220.0, Some(geom)));
        assert!(!should_swallow_review_click(100.0, 100.0, Some(geom)));
        assert!(!should_swallow_review_click(450.0, 305.0, None));

        let invalid = ReviewHudGeometry {
            reject_button: HudBounds {
                x: 900.0,
                y: 290.0,
                width: 100.0,
                height: 36.0,
            },
            ..geom
        };
        assert!(!should_swallow_review_click(450.0, 305.0, Some(invalid)));
    }
}
