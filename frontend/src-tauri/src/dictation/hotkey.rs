//! Global push-to-talk key via a low-level keyboard hook (Windows).
//!
//! The Copilot key on Windows 11 keyboards arrives as LWin + LShift + F23. We swallow the F23
//! press/release (so the Copilot app does not open) and inject an unassigned "mask" key so the
//! shell does not treat the lone Win press as a request to open the Start menu.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Mutex;

use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYBD_EVENT_FLAGS, KEYEVENTF_KEYUP,
    VIRTUAL_KEY,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, GetMessageW, PostThreadMessageW, SetWindowsHookExW, UnhookWindowsHookEx,
    HC_ACTION, KBDLLHOOKSTRUCT, LLKHF_INJECTED, MSG, WH_KEYBOARD_LL, WM_KEYDOWN, WM_QUIT,
    WM_SYSKEYDOWN,
};

/// What the hook reports to the dictation worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyEvent {
    Pressed,
    Released,
    /// The key was used as part of a shortcut (another key went down while it was held).
    Cancelled,
}

/// A push-to-talk key the user can pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    vk: u32,
    /// Swallow the key so other apps never see it (dedicated keys). Modifier keys pass through.
    swallow: bool,
    /// Inject a mask key so releasing Win/Alt does not open the Start menu / menu bar.
    mask: bool,
}

const VK_F23: u32 = 0x86;
const VK_RCONTROL: u32 = 0xA3;
const VK_RMENU: u32 = 0xA5;
const VK_LWIN: u32 = 0x5B;
const VK_RWIN: u32 = 0x5C;
const VK_LSHIFT: u32 = 0xA0;
const VK_RSHIFT: u32 = 0xA1;
const VK_SHIFT: u32 = 0x10;
/// Unassigned virtual key, used only to "consume" a Win/Alt press (same trick AutoHotkey uses).
const VK_MASK: u16 = 0xE8;

/// Keys offered in settings, as (id, label). Ids are stored in settings.
pub const SUPPORTED_KEYS: &[(&str, &str)] = &[
    ("copilot", "Copilot key"),
    ("right_ctrl", "Right Ctrl"),
    ("right_alt", "Right Alt"),
    ("scroll_lock", "Scroll Lock"),
    ("pause", "Pause / Break"),
    ("f13", "F13"),
    ("f14", "F14"),
    ("f15", "F15"),
    ("f16", "F16"),
    ("f17", "F17"),
    ("f18", "F18"),
    ("f19", "F19"),
    ("f20", "F20"),
];

pub fn binding_for(id: &str) -> Option<Binding> {
    let dedicated = |vk| Some(Binding { vk, swallow: true, mask: false });
    match id {
        "copilot" => Some(Binding { vk: VK_F23, swallow: true, mask: true }),
        "right_ctrl" => Some(Binding { vk: VK_RCONTROL, swallow: false, mask: false }),
        "right_alt" => Some(Binding { vk: VK_RMENU, swallow: false, mask: true }),
        "scroll_lock" => dedicated(0x91),
        "pause" => dedicated(0x13),
        _ => {
            let n: u32 = id.strip_prefix('f')?.parse().ok()?;
            (13..=24).contains(&n).then(|| Binding { vk: 0x7C + (n - 13), swallow: true, mask: false })
        }
    }
}

static BINDING_VK: AtomicU32 = AtomicU32::new(0);
static BINDING_SWALLOW: AtomicBool = AtomicBool::new(false);
static BINDING_MASK: AtomicBool = AtomicBool::new(false);
static HELD: AtomicBool = AtomicBool::new(false);
/// Test mode (`MEETILY_DICTATION_TEST=1`): also react to simulated key presses, so the whole
/// hotkey-to-paste path can be exercised by a script.
static ALLOW_INJECTED: AtomicBool = AtomicBool::new(false);
static SENDER: Mutex<Option<Sender<KeyEvent>>> = Mutex::new(None);
static HOOK_THREAD: Mutex<Option<(u32, std::thread::JoinHandle<()>)>> = Mutex::new(None);

fn send(event: KeyEvent) {
    if let Some(sender) = SENDER.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        let _ = sender.send(event);
    }
}

fn send_mask_key() {
    let key = |flags: KEYBD_EVENT_FLAGS| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(VK_MASK),
                wScan: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };
    let inputs = [key(KEYBD_EVENT_FLAGS(0)), key(KEYEVENTF_KEYUP)];
    unsafe {
        SendInput(&inputs, std::mem::size_of::<INPUT>() as i32);
    }
}

/// Decide what to do with one physical key event. Returns true to swallow it.
fn handle_key(vk: u32, down: bool) -> bool {
    let target = BINDING_VK.load(Ordering::Relaxed);
    if target == 0 || vk == VK_MASK as u32 {
        return false;
    }
    if vk == target {
        let swallow = BINDING_SWALLOW.load(Ordering::Relaxed);
        if down {
            // Auto-repeat sends more key-downs while held; report the first one only.
            if !HELD.swap(true, Ordering::SeqCst) {
                if BINDING_MASK.load(Ordering::Relaxed) {
                    send_mask_key();
                }
                send(KeyEvent::Pressed);
            }
        } else if HELD.swap(false, Ordering::SeqCst) {
            send(KeyEvent::Released);
        }
        return swallow;
    }
    // Another key pressed while ours is held: it is being used as a shortcut modifier.
    // The Copilot key's own Win+Shift arrive before F23, so they never get here while held.
    let part_of_copilot = target == VK_F23
        && matches!(vk, VK_LWIN | VK_RWIN | VK_LSHIFT | VK_RSHIFT | VK_SHIFT);
    if down && !part_of_copilot && HELD.swap(false, Ordering::SeqCst) {
        send(KeyEvent::Cancelled);
    }
    false
}

unsafe extern "system" fn hook_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 {
        let event = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
        if event.flags.0 & LLKHF_INJECTED.0 == 0 || ALLOW_INJECTED.load(Ordering::Relaxed) {
            let message = wparam.0 as u32;
            let down = message == WM_KEYDOWN || message == WM_SYSKEYDOWN;
            if handle_key(event.vkCode, down) {
                return LRESULT(1);
            }
        }
    }
    CallNextHookEx(None, code, wparam, lparam)
}

/// Install the hook on its own thread (hooks need a message loop) and report key events to
/// `sender`. Replaces any previous hook.
pub fn start(binding: Binding, sender: Sender<KeyEvent>) -> anyhow::Result<()> {
    stop();
    BINDING_VK.store(binding.vk, Ordering::SeqCst);
    BINDING_SWALLOW.store(binding.swallow, Ordering::SeqCst);
    BINDING_MASK.store(binding.mask, Ordering::SeqCst);
    HELD.store(false, Ordering::SeqCst);
    ALLOW_INJECTED.store(std::env::var("MEETILY_DICTATION_TEST").as_deref() == Ok("1"), Ordering::SeqCst);
    *SENDER.lock().unwrap_or_else(|e| e.into_inner()) = Some(sender);

    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<u32, String>>();
    let handle = std::thread::Builder::new()
        .name("dictation-hotkey".into())
        .spawn(move || unsafe {
            let module = GetModuleHandleW(None).ok();
            let hook = match SetWindowsHookExW(WH_KEYBOARD_LL, Some(hook_proc), module.map(Into::into), 0) {
                Ok(hook) => hook,
                Err(error) => {
                    let _ = ready_tx.send(Err(error.to_string()));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(GetCurrentThreadId()));
            let mut message = MSG::default();
            while GetMessageW(&mut message, None, 0, 0).as_bool() {}
            let _ = UnhookWindowsHookEx(hook);
        })?;

    match ready_rx.recv() {
        Ok(Ok(thread_id)) => {
            *HOOK_THREAD.lock().unwrap_or_else(|e| e.into_inner()) = Some((thread_id, handle));
            Ok(())
        }
        Ok(Err(error)) => Err(anyhow::anyhow!("Could not install keyboard hook: {}", error)),
        Err(_) => Err(anyhow::anyhow!("Keyboard hook thread exited")),
    }
}

/// Remove the hook. Safe to call when it is not installed.
pub fn stop() {
    BINDING_VK.store(0, Ordering::SeqCst);
    let thread = HOOK_THREAD.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some((thread_id, handle)) = thread {
        unsafe {
            let _ = PostThreadMessageW(thread_id, WM_QUIT, WPARAM(0), LPARAM(0));
        }
        let _ = handle.join();
    }
    *SENDER.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_offered_key_has_a_binding() {
        for (id, _) in SUPPORTED_KEYS {
            assert!(binding_for(id).is_some(), "{id}");
        }
        assert_eq!(binding_for("f13").unwrap().vk, 0x7C);
        assert_eq!(binding_for("f24").unwrap().vk, 0x87);
        assert!(binding_for("f25").is_none());
        assert!(binding_for("bogus").is_none());
    }
}
