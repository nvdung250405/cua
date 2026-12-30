// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Linux human-input takeover hook:
//! - **X11**: dedicated background thread (`"cua-takeover-x11"`) subscribing
//!   to XInput2 `XI_RawMotion`, `XI_RawButtonPress`, and `XI_RawKeyPress`,
//!   filtering out Cua Driver's MPX master/slave device IDs, and installing a
//!   narrow `XGrabKey` solely for the configured [`KillSwitchChord`] so it is
//!   swallowed before reaching the focused app.
//! - **Wayland / XWayland**: degrades gracefully to
//!   [`TakeoverHookCapability::Unavailable`] so `cua_driver_core::pacing`
//!   refuses `ActuationProfile::Fast` (QAS-6).

use std::os::raw::{c_int, c_uint};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use cua_driver_core::user_takeover::{
    monotonic_now_us, HumanInputEvent, KillSwitchChord, ModifierMask, TakeoverHookCapability,
};

use crate::desktop::Desktop;

/// Pure filter deciding whether an XInput2 `deviceid`/`sourceid` belongs to
/// Cua Driver's MPX pool.
pub fn is_agent_x11_device(device_id: i32, agent_device_ids: &[i32]) -> bool {
    agent_device_ids.contains(&device_id)
}

/// Pure desktop classification gate: Wayland and XWayland sessions without a
/// global input hook immediately report [`TakeoverHookCapability::Unavailable`].
pub const fn capability_for_desktop(desktop: Desktop) -> Option<TakeoverHookCapability> {
    match desktop {
        Desktop::X11 => None,
        Desktop::Wayland(_) | Desktop::XWayland(_) => Some(TakeoverHookCapability::Unavailable {
            reason: "wayland_no_global_input_hook",
        }),
    }
}

/// Map a canonical lowercase [`KillSwitchChord`] key name to its X11 KeySym.
pub fn key_name_to_x11_keysym(key: &str) -> Option<u64> {
    match key {
        "esc" => Some(0xFF1B),
        "backspace" => Some(0xFF08),
        "pause" => Some(0xFF13),
        "delete" => Some(0xFFFF),
        "enter" => Some(0xFF0D),
        "tab" => Some(0xFF09),
        "space" => Some(0x0020),
        "f1" => Some(0xFFBE),
        "f2" => Some(0xFFBF),
        "f3" => Some(0xFFC0),
        "f4" => Some(0xFFC1),
        "f5" => Some(0xFFC2),
        "f6" => Some(0xFFC3),
        "f7" => Some(0xFFC4),
        "f8" => Some(0xFFC5),
        "f9" => Some(0xFFC6),
        "f10" => Some(0xFFC7),
        "f11" => Some(0xFFC8),
        "f12" => Some(0xFFC9),
        single if single.len() == 1 => {
            let b = single.as_bytes()[0];
            if b.is_ascii_lowercase() || b.is_ascii_digit() {
                Some(u64::from(b))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Convert a [`ModifierMask`] to the corresponding X11 grab modifier mask.
pub const fn modifiers_to_x11_mask(mods: ModifierMask) -> c_uint {
    let mut mask: c_uint = 0;
    if mods.contains(ModifierMask::CTRL) {
        mask |= x11::xlib::ControlMask;
    }
    if mods.contains(ModifierMask::ALT) {
        mask |= x11::xlib::Mod1Mask;
    }
    if mods.contains(ModifierMask::SHIFT) {
        mask |= x11::xlib::ShiftMask;
    }
    if mods.contains(ModifierMask::CMD) {
        mask |= x11::xlib::Mod4Mask;
    }
    mask
}

const IGNORED_LOCK_MASKS: [c_uint; 4] = [
    0,
    x11::xlib::LockMask,
    x11::xlib::Mod2Mask,
    x11::xlib::LockMask | x11::xlib::Mod2Mask,
];

unsafe fn query_root_pointer(
    display: *mut x11::xlib::Display,
    root: x11::xlib::Window,
) -> (f64, f64) {
    let mut root_ret: x11::xlib::Window = 0;
    let mut child_ret: x11::xlib::Window = 0;
    let mut root_x: c_int = 0;
    let mut root_y: c_int = 0;
    let mut win_x: c_int = 0;
    let mut win_y: c_int = 0;
    let mut mask_ret: c_uint = 0;
    if x11::xlib::XQueryPointer(
        display,
        root,
        &mut root_ret,
        &mut child_ret,
        &mut root_x,
        &mut root_y,
        &mut win_x,
        &mut win_y,
        &mut mask_ret,
    ) != 0
    {
        (f64::from(root_x), f64::from(root_y))
    } else {
        (0.0, 0.0)
    }
}

/// Active handle owning the X11 takeover hook thread. Dropping it ungrabs the
/// kill-switch chord, closes the dedicated X11 display, and joins the thread.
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

/// Start the Linux global takeover hook on X11, or report
/// [`TakeoverHookCapability::Unavailable`] cleanly on Wayland / headless X11.
pub fn start_takeover_hook(
    kill_switch: KillSwitchChord,
    tx: SyncSender<HumanInputEvent>,
) -> (TakeoverHookCapability, Option<TakeoverHookHandle>) {
    if let Some(unavailable) = capability_for_desktop(crate::desktop::desktop()) {
        return (unavailable, None);
    }

    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let (ready_tx, ready_rx) = sync_channel::<Result<(), &'static str>>(1);

    let spawned = std::thread::Builder::new()
        .name("cua-takeover-x11".into())
        .spawn(move || {
            let Ok(display) = super::open_display() else {
                let _ = ready_tx.send(Err("x11_display_unavailable"));
                return;
            };
            if super::require_xi2(display.0).is_err() {
                let _ = ready_tx.send(Err("x11_xi2_unavailable"));
                return;
            }
            let Some(xi_opcode) = super::xinput_opcode(display.0) else {
                let _ = ready_tx.send(Err("x11_xi2_unavailable"));
                return;
            };

            let root = unsafe { x11::xlib::XDefaultRootWindow(display.0) };
            let mut mask_bits = vec![0u8; super::xi_mask_len()];
            x11::xinput2::XISetMask(&mut mask_bits, x11::xinput2::XI_RawMotion);
            x11::xinput2::XISetMask(&mut mask_bits, x11::xinput2::XI_RawButtonPress);
            x11::xinput2::XISetMask(&mut mask_bits, x11::xinput2::XI_RawKeyPress);
            let mut evmask = x11::xinput2::XIEventMask {
                deviceid: x11::xinput2::XIAllDevices,
                mask_len: mask_bits.len() as c_int,
                mask: mask_bits.as_mut_ptr(),
            };
            let rc = unsafe { x11::xinput2::XISelectEvents(display.0, root, &mut evmask, 1) };
            if rc != 0 {
                let _ = ready_tx.send(Err("x11_xiselectevents_failed"));
                return;
            }

            // Grab only the configured Global Kill-Switch chord on the root window
            // (under a non-fatal XErrorHandler in case a WM already grabbed it).
            let grabbed_chord = key_name_to_x11_keysym(kill_switch.key).and_then(|keysym| {
                let keycode = unsafe {
                    x11::xlib::XKeysymToKeycode(display.0, keysym as x11::xlib::KeySym)
                };
                if keycode == 0 {
                    return None;
                }
                let base_mask = modifiers_to_x11_mask(kill_switch.modifiers);
                unsafe {
                    let prev = x11::xlib::XSetErrorHandler(Some(super::ignore_x_error));
                    for extra in IGNORED_LOCK_MASKS {
                        x11::xlib::XGrabKey(
                            display.0,
                            c_int::from(keycode),
                            base_mask | extra,
                            root,
                            0,
                            x11::xlib::GrabModeAsync,
                            x11::xlib::GrabModeAsync,
                        );
                    }
                    x11::xlib::XSync(display.0, 0);
                    x11::xlib::XSetErrorHandler(prev);
                }
                Some((keycode, base_mask))
            });

            unsafe { x11::xlib::XSync(display.0, 0) };
            let _ = ready_tx.send(Ok(()));

            let mut cached_agent_ids: Vec<i32> = Vec::new();
            let fd = unsafe { x11::xlib::XConnectionNumber(display.0) };

            while !stop_flag.load(Ordering::Acquire) {
                if unsafe { x11::xlib::XPending(display.0) } == 0 {
                    let mut pfd = libc::pollfd {
                        fd,
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    unsafe { libc::poll(&mut pfd, 1, 25) };
                    continue;
                }

                let mut ev: x11::xlib::XEvent = unsafe { std::mem::zeroed() };
                unsafe { x11::xlib::XNextEvent(display.0, &mut ev) };

                if ev.get_type() == x11::xlib::KeyPress {
                    let _ = tx.try_send(HumanInputEvent::KillSwitch {
                        monotonic_us: monotonic_now_us(),
                    });
                    continue;
                }

                if ev.get_type() != x11::xlib::GenericEvent {
                    continue;
                }
                let mut cookie = unsafe { ev.generic_event_cookie };
                if cookie.extension != xi_opcode {
                    continue;
                }
                if cookie.evtype != x11::xinput2::XI_RawMotion
                    && cookie.evtype != x11::xinput2::XI_RawButtonPress
                    && cookie.evtype != x11::xinput2::XI_RawKeyPress
                {
                    continue;
                }
                if unsafe { x11::xlib::XGetEventData(display.0, &mut cookie) } == 0 {
                    continue;
                }
                let raw_ids = unsafe { (cookie.data as *const x11::xinput2::XIRawEvent).as_ref() }
                    .map(|raw| (raw.deviceid, raw.sourceid));
                unsafe { x11::xlib::XFreeEventData(display.0, &mut cookie) };

                let Some((device_id, source_id)) = raw_ids else {
                    continue;
                };
                if let Some(fresh) = super::try_snapshot_agent_device_ids() {
                    cached_agent_ids = fresh;
                }
                if is_agent_x11_device(device_id, &cached_agent_ids)
                    || is_agent_x11_device(source_id, &cached_agent_ids)
                {
                    continue;
                }

                let now_us = monotonic_now_us();
                let event = match cookie.evtype {
                    x11::xinput2::XI_RawMotion => {
                        let (x, y) = unsafe { query_root_pointer(display.0, root) };
                        HumanInputEvent::PointerMove {
                            x,
                            y,
                            monotonic_us: now_us,
                        }
                    }
                    x11::xinput2::XI_RawButtonPress => {
                        let (x, y) = unsafe { query_root_pointer(display.0, root) };
                        HumanInputEvent::PointerButton {
                            x,
                            y,
                            monotonic_us: now_us,
                        }
                    }
                    x11::xinput2::XI_RawKeyPress => HumanInputEvent::KeyDown {
                        monotonic_us: now_us,
                    },
                    _ => continue,
                };
                let _ = tx.try_send(event);
            }

            if let Some((keycode, base_mask)) = grabbed_chord {
                unsafe {
                    let prev = x11::xlib::XSetErrorHandler(Some(super::ignore_x_error));
                    for extra in IGNORED_LOCK_MASKS {
                        x11::xlib::XUngrabKey(
                            display.0,
                            c_int::from(keycode),
                            base_mask | extra,
                            root,
                        );
                    }
                    x11::xlib::XSync(display.0, 0);
                    x11::xlib::XSetErrorHandler(prev);
                }
            }
        });

    let Ok(join) = spawned else {
        return (
            TakeoverHookCapability::Unavailable {
                reason: "x11_takeover_thread_spawn_failed",
            },
            None,
        );
    };

    match ready_rx.recv_timeout(Duration::from_secs(2)) {
        Ok(Ok(())) => (
            TakeoverHookCapability::EventDriven,
            Some(TakeoverHookHandle {
                stop,
                join: Some(join),
            }),
        ),
        Ok(Err(reason)) => {
            let _ = join.join();
            (TakeoverHookCapability::Unavailable { reason }, None)
        }
        Err(_) => {
            stop.store(true, Ordering::Release);
            let _ = join.join();
            (
                TakeoverHookCapability::Unavailable {
                    reason: "x11_display_unavailable",
                },
                None,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::desktop::Compositor;

    #[test]
    fn x11_device_filter_separates_mpx_pool_from_physical_hardware() {
        let agent_ids = [12, 13, 18, 19];
        assert!(is_agent_x11_device(12, &agent_ids));
        assert!(is_agent_x11_device(19, &agent_ids));
        assert!(!is_agent_x11_device(2, &agent_ids));
        assert!(!is_agent_x11_device(3, &agent_ids));
        assert!(!is_agent_x11_device(9, &[]));
    }

    #[test]
    fn wayland_and_xwayland_report_unavailable_for_qas6_fast_profile_gate() {
        assert_eq!(capability_for_desktop(Desktop::X11), None);
        assert_eq!(
            capability_for_desktop(Desktop::Wayland(Compositor::Other)),
            Some(TakeoverHookCapability::Unavailable {
                reason: "wayland_no_global_input_hook",
            })
        );
        assert_eq!(
            capability_for_desktop(Desktop::XWayland(Compositor::Hyprland)),
            Some(TakeoverHookCapability::Unavailable {
                reason: "wayland_no_global_input_hook",
            })
        );

        assert_eq!(key_name_to_x11_keysym("x"), Some(u64::from(b'x')));
        assert_eq!(key_name_to_x11_keysym("esc"), Some(0xFF1B));
        assert_eq!(key_name_to_x11_keysym("backspace"), Some(0xFF08));
        assert_eq!(
            modifiers_to_x11_mask(ModifierMask::CTRL | ModifierMask::ALT),
            x11::xlib::ControlMask | x11::xlib::Mod1Mask
        );
    }
}
