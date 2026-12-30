// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Cua AI, Inc.

//! Low-level Windows human-input takeover hook (`WH_MOUSE_LL` + `WH_KEYBOARD_LL`).
//!
//! Runs on a dedicated message-pump thread (`"cua-takeover-win"`), only when
//! explicitly started for `--profile copilot`. Callbacks never acquire a
//! mutex, never perform I/O, and filter out all events stamped with
//! [`AGENT_INPUT_EXTRA_INFO`] (or `LLMHF_INJECTED` for synthetic pointers).
//! When a keystroke matches the configured [`KillSwitchChord`], the callback
//! emits [`HumanInputEvent::KillSwitch`] via non-blocking `try_send` and
//! returns `LRESULT(1)` so the hotkey is swallowed before reaching the active
//! application.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::thread::JoinHandle;
use std::time::Duration;

use cua_driver_core::user_takeover::{
    active_review_hud_geometry, monotonic_now_us, HumanInputEvent, KillSwitchChord,
    KillSwitchMatcher, ModifierMask, ReviewHudGeometry, TakeoverHookCapability,
};
use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_CONTROL, VK_LWIN, VK_MENU, VK_RWIN, VK_SHIFT,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetMessageW, PeekMessageW, PostThreadMessageW,
    SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx, HC_ACTION, KBDLLHOOKSTRUCT,
    MSLLHOOKSTRUCT, MSG, PM_NOREMOVE, WH_KEYBOARD_LL, WH_MOUSE_LL, WM_KEYDOWN, WM_LBUTTONDOWN,
    WM_LBUTTONUP, WM_MBUTTONDOWN, WM_MBUTTONUP, WM_MOUSEMOVE, WM_QUIT, WM_RBUTTONDOWN,
    WM_RBUTTONUP, WM_SYSKEYDOWN, WM_XBUTTONDOWN, WM_XBUTTONUP,
};

pub use super::AGENT_INPUT_EXTRA_INFO;

/// `LLMHF_INJECTED` flag in `MSLLHOOKSTRUCT.flags` indicating injected pointer input.
pub const LLMHF_INJECTED: u32 = 0x0000_0001;

/// Pure filter deciding whether a Windows low-level mouse hook event came from
/// Cua Driver (tagged `SendInput` or synthetic pointer injection).
pub const fn is_agent_mouse_event(extra_info: usize, flags: u32) -> bool {
    extra_info == AGENT_INPUT_EXTRA_INFO || (flags & LLMHF_INJECTED) != 0
}

/// Pure filter deciding whether a Windows low-level keyboard hook event came
/// from Cua Driver's tagged `SendInput`.
pub const fn is_agent_key_event(extra_info: usize) -> bool {
    extra_info == AGENT_INPUT_EXTRA_INFO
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

/// Map a Windows virtual-key code (`KBDLLHOOKSTRUCT.vkCode`) to its canonical
/// lowercase [`KillSwitchChord`] key name.
pub const fn vk_to_key_name(vk: u32) -> Option<&'static str> {
    match vk {
        0x08 => Some("backspace"),
        0x09 => Some("tab"),
        0x0D => Some("enter"),
        0x13 => Some("pause"),
        0x1B => Some("esc"),
        0x20 => Some("space"),
        0x2E => Some("delete"),
        0x30 => Some("0"),
        0x31 => Some("1"),
        0x32 => Some("2"),
        0x33 => Some("3"),
        0x34 => Some("4"),
        0x35 => Some("5"),
        0x36 => Some("6"),
        0x37 => Some("7"),
        0x38 => Some("8"),
        0x39 => Some("9"),
        0x41 => Some("a"),
        0x42 => Some("b"),
        0x43 => Some("c"),
        0x44 => Some("d"),
        0x45 => Some("e"),
        0x46 => Some("f"),
        0x47 => Some("g"),
        0x48 => Some("h"),
        0x49 => Some("i"),
        0x4A => Some("j"),
        0x4B => Some("k"),
        0x4C => Some("l"),
        0x4D => Some("m"),
        0x4E => Some("n"),
        0x4F => Some("o"),
        0x50 => Some("p"),
        0x51 => Some("q"),
        0x52 => Some("r"),
        0x53 => Some("s"),
        0x54 => Some("t"),
        0x55 => Some("u"),
        0x56 => Some("v"),
        0x57 => Some("w"),
        0x58 => Some("x"),
        0x59 => Some("y"),
        0x5A => Some("z"),
        0x70 => Some("f1"),
        0x71 => Some("f2"),
        0x72 => Some("f3"),
        0x73 => Some("f4"),
        0x74 => Some("f5"),
        0x75 => Some("f6"),
        0x76 => Some("f7"),
        0x77 => Some("f8"),
        0x78 => Some("f9"),
        0x79 => Some("f10"),
        0x7A => Some("f11"),
        0x7B => Some("f12"),
        _ => None,
    }
}

struct HookDispatch {
    matcher: KillSwitchMatcher,
    tx: SyncSender<HumanInputEvent>,
    swallowed_review_left_down: AtomicBool,
    swallowed_review_right_down: AtomicBool,
    swallowed_review_middle_down: AtomicBool,
    swallowed_review_x_down: AtomicBool,
}

// Win32 invokes low-level hook procedures synchronously on the thread that
// installed them. Storing the dispatch pointer in thread-local storage avoids
// any global mutex or cross-thread lifetime hazard on the `< 50 us` hot path.
thread_local! {
    static HOOK_DISPATCH: Cell<*const HookDispatch> = const { Cell::new(std::ptr::null()) };
}

unsafe fn current_modifiers() -> ModifierMask {
    let down = |vk: u16| (GetAsyncKeyState(i32::from(vk)) as u16 & 0x8000) != 0;
    let mut mask = ModifierMask::NONE;
    if down(VK_CONTROL.0) {
        mask |= ModifierMask::CTRL;
    }
    if down(VK_MENU.0) {
        mask |= ModifierMask::ALT;
    }
    if down(VK_SHIFT.0) {
        mask |= ModifierMask::SHIFT;
    }
    if down(VK_LWIN.0) || down(VK_RWIN.0) {
        mask |= ModifierMask::CMD;
    }
    mask
}

unsafe extern "system" fn mouse_hook_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 && lparam.0 != 0 {
        let dispatch_ptr = HOOK_DISPATCH.with(Cell::get);
        if !dispatch_ptr.is_null() {
            let info = &*(lparam.0 as *const MSLLHOOKSTRUCT);
            if !is_agent_mouse_event(info.dwExtraInfo, info.flags) {
                let dispatch = &*dispatch_ptr;
                let msg = wparam.0 as u32;
                match msg {
                    WM_MOUSEMOVE => {
                        let _ = dispatch.tx.try_send(HumanInputEvent::PointerMove {
                            x: f64::from(info.pt.x),
                            y: f64::from(info.pt.y),
                            monotonic_us: monotonic_now_us(),
                        });
                    }
                    WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN | WM_XBUTTONDOWN => {
                        let x = f64::from(info.pt.x);
                        let y = f64::from(info.pt.y);
                        let _ = dispatch.tx.try_send(HumanInputEvent::PointerButton {
                            x,
                            y,
                            monotonic_us: monotonic_now_us(),
                        });
                        if should_swallow_review_click(x, y, active_review_hud_geometry()) {
                            let flag = match msg {
                                WM_LBUTTONDOWN => &dispatch.swallowed_review_left_down,
                                WM_RBUTTONDOWN => &dispatch.swallowed_review_right_down,
                                WM_MBUTTONDOWN => &dispatch.swallowed_review_middle_down,
                                _ => &dispatch.swallowed_review_x_down,
                            };
                            flag.store(true, Ordering::Release);
                            // Swallow the click so it does not leak through the
                            // click-through overlay into the underlying app.
                            return LRESULT(1);
                        }
                    }
                    WM_LBUTTONUP | WM_RBUTTONUP | WM_MBUTTONUP | WM_XBUTTONUP => {
                        let flag = match msg {
                            WM_LBUTTONUP => &dispatch.swallowed_review_left_down,
                            WM_RBUTTONUP => &dispatch.swallowed_review_right_down,
                            WM_MBUTTONUP => &dispatch.swallowed_review_middle_down,
                            _ => &dispatch.swallowed_review_x_down,
                        };
                        if flag.swap(false, Ordering::AcqRel) {
                            // Swallow the matching button-up so the underlying
                            // window never receives an orphan release event.
                            return LRESULT(1);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    CallNextHookEx(None, code, wparam, lparam)
}

unsafe extern "system" fn keyboard_hook_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 && lparam.0 != 0 {
        let msg = wparam.0 as u32;
        if msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN {
            let dispatch_ptr = HOOK_DISPATCH.with(Cell::get);
            if !dispatch_ptr.is_null() {
                let info = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
                if !is_agent_key_event(info.dwExtraInfo) {
                    let dispatch = &*dispatch_ptr;
                    if let Some(key_name) = vk_to_key_name(info.vkCode) {
                        if dispatch.matcher.matches(current_modifiers(), key_name) {
                            let _ = dispatch.tx.try_send(HumanInputEvent::KillSwitch {
                                monotonic_us: monotonic_now_us(),
                            });
                            // Swallow the Global Kill-Switch chord so the key never leaks into
                            // the focused application.
                            return LRESULT(1);
                        }
                    }
                    let _ = dispatch.tx.try_send(HumanInputEvent::KeyDown {
                        monotonic_us: monotonic_now_us(),
                    });
                }
            }
        }
    }
    CallNextHookEx(None, code, wparam, lparam)
}

/// Active handle owning the dedicated Windows hook thread. Dropping it posts
/// `WM_QUIT`, unhooks both hooks, and joins the thread cleanly.
pub struct TakeoverHookHandle {
    thread_id: u32,
    join: Option<JoinHandle<()>>,
}

impl Drop for TakeoverHookHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = PostThreadMessageW(self.thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
        }
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// Start the global Windows low-level mouse + keyboard takeover hooks on a
/// dedicated Win32 message-pump thread.
pub fn start_takeover_hook(
    kill_switch: KillSwitchChord,
    tx: SyncSender<HumanInputEvent>,
) -> (TakeoverHookCapability, Option<TakeoverHookHandle>) {
    let (ready_tx, ready_rx) = sync_channel::<Result<u32, &'static str>>(1);
    let spawned = std::thread::Builder::new()
        .name("cua-takeover-win".into())
        .spawn(move || unsafe {
            // Ensure this thread's message queue exists before signalling the
            // parent thread so an immediate `Drop` -> `PostThreadMessageW(WM_QUIT)`
            // cannot race ahead of queue creation.
            let mut msg = MSG::default();
            let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);

            let dispatch = Box::into_raw(Box::new(HookDispatch {
                matcher: KillSwitchMatcher::new(kill_switch),
                tx,
                swallowed_review_left_down: AtomicBool::new(false),
                swallowed_review_right_down: AtomicBool::new(false),
                swallowed_review_middle_down: AtomicBool::new(false),
                swallowed_review_x_down: AtomicBool::new(false),
            }));
            HOOK_DISPATCH.with(|slot| slot.set(dispatch));

            let mouse_hook = match SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_hook_proc), None, 0) {
                Ok(hook) => hook,
                Err(_) => {
                    HOOK_DISPATCH.with(|slot| slot.set(std::ptr::null()));
                    drop(Box::from_raw(dispatch));
                    let _ = ready_tx.send(Err("windows_hook_install_failed"));
                    return;
                }
            };
            let key_hook = match SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_hook_proc), None, 0)
            {
                Ok(hook) => hook,
                Err(_) => {
                    let _ = UnhookWindowsHookEx(mouse_hook);
                    HOOK_DISPATCH.with(|slot| slot.set(std::ptr::null()));
                    drop(Box::from_raw(dispatch));
                    let _ = ready_tx.send(Err("windows_hook_install_failed"));
                    return;
                }
            };

            let thread_id = GetCurrentThreadId();
            let _ = ready_tx.send(Ok(thread_id));

            while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            let _ = UnhookWindowsHookEx(key_hook);
            let _ = UnhookWindowsHookEx(mouse_hook);
            HOOK_DISPATCH.with(|slot| slot.set(std::ptr::null()));
            drop(Box::from_raw(dispatch));
        });

    let Ok(join) = spawned else {
        return (
            TakeoverHookCapability::Unavailable {
                reason: "windows_hook_thread_spawn_failed",
            },
            None,
        );
    };

    match ready_rx.recv_timeout(Duration::from_secs(2)) {
        Ok(Ok(thread_id)) => (
            TakeoverHookCapability::EventDriven,
            Some(TakeoverHookHandle {
                thread_id,
                join: Some(join),
            }),
        ),
        Ok(Err(reason)) => {
            let _ = join.join();
            (TakeoverHookCapability::Unavailable { reason }, None)
        }
        Err(_) => (
            TakeoverHookCapability::Unavailable {
                reason: "windows_hook_install_failed",
            },
            None,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::keyboard::{scanned_key_input, sentinel_key_input, unicode_key_input};
    use crate::input::mouse::mouse_input;
    use windows::Win32::UI::Input::KeyboardAndMouse::{MOUSEEVENTF_MOVE, VK_A};

    #[test]
    fn all_send_input_builders_stamp_agent_extra_info() {
        let mouse = mouse_input((10, 20), 0, MOUSEEVENTF_MOVE);
        let sentinel = sentinel_key_input(false);
        let unicode = unicode_key_input(u16::from(b'x'), false);
        let scanned = scanned_key_input(VK_A, 0x1E, false);

        unsafe {
            assert_eq!(mouse.Anonymous.mi.dwExtraInfo, AGENT_INPUT_EXTRA_INFO);
            assert_eq!(sentinel.Anonymous.ki.dwExtraInfo, AGENT_INPUT_EXTRA_INFO);
            assert_eq!(unicode.Anonymous.ki.dwExtraInfo, AGENT_INPUT_EXTRA_INFO);
            assert_eq!(scanned.Anonymous.ki.dwExtraInfo, AGENT_INPUT_EXTRA_INFO);
        }
    }

    #[test]
    fn event_filters_and_vk_mapping_work_without_win32_hooks() {
        assert!(is_agent_mouse_event(AGENT_INPUT_EXTRA_INFO, 0));
        assert!(is_agent_mouse_event(0, LLMHF_INJECTED));
        assert!(!is_agent_mouse_event(0, 0));
        assert!(!is_agent_mouse_event(0xDEAD_BEEF, 0));

        assert!(is_agent_key_event(AGENT_INPUT_EXTRA_INFO));
        assert!(!is_agent_key_event(0));
        assert!(!is_agent_key_event(0xDEAD_BEEF));

        assert_eq!(vk_to_key_name(0x1B), Some("esc"));
        assert_eq!(vk_to_key_name(0x08), Some("backspace"));
        assert_eq!(vk_to_key_name(0x13), Some("pause"));
        assert_eq!(vk_to_key_name(0x58), Some("x"));
        assert_eq!(vk_to_key_name(0x30), Some("0"));
        assert_eq!(vk_to_key_name(0x70), Some("f1"));
        assert_eq!(vk_to_key_name(0xFF), None);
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
