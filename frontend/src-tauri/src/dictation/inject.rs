//! Put dictated text into whatever app has keyboard focus (Windows).

use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use windows::core::w;
use windows::Win32::Foundation::{HANDLE, HGLOBAL};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, GetClipboardData, IsClipboardFormatAvailable, OpenClipboard,
    RegisterClipboardFormatW, SetClipboardData,
};
use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock, GMEM_MOVEABLE};
use windows::Win32::System::Ole::CF_UNICODETEXT;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYBD_EVENT_FLAGS,
    KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, VIRTUAL_KEY, VK_CONTROL, VK_LWIN, VK_MENU, VK_RWIN,
    VK_SHIFT, VK_V,
};

fn key_input(vk: u16, scan: u16, flags: KEYBD_EVENT_FLAGS) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VIRTUAL_KEY(vk),
                wScan: scan,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    }
}

fn send(inputs: &[INPUT]) -> Result<()> {
    let sent = unsafe { SendInput(inputs, std::mem::size_of::<INPUT>() as i32) };
    if sent as usize != inputs.len() {
        return Err(anyhow!("Windows blocked simulated keystrokes (is an admin app focused?)"));
    }
    Ok(())
}

/// Wait (up to 1.5 s) until the user lets go of Ctrl/Shift/Alt/Win, so they do not combine
/// with the keys we send.
fn wait_for_modifiers_released() {
    let deadline = Instant::now() + Duration::from_millis(1500);
    let held = || {
        [VK_CONTROL, VK_SHIFT, VK_MENU, VK_LWIN, VK_RWIN]
            .iter()
            .any(|vk| unsafe { GetAsyncKeyState(vk.0 as i32) } as u16 & 0x8000 != 0)
    };
    while held() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(15));
    }
}

/// Clipboard access that is always closed again, even on error.
struct Clipboard;

impl Clipboard {
    fn open() -> Result<Self> {
        // Another app may hold the clipboard for a moment; retry briefly.
        for _ in 0..20 {
            if unsafe { OpenClipboard(None) }.is_ok() {
                return Ok(Clipboard);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Err(anyhow!("Clipboard is busy"))
    }

    fn text(&self) -> Option<Vec<u16>> {
        unsafe {
            IsClipboardFormatAvailable(CF_UNICODETEXT.0 as u32).ok()?;
            let handle = GetClipboardData(CF_UNICODETEXT.0 as u32).ok()?;
            let memory = HGLOBAL(handle.0);
            let pointer = GlobalLock(memory) as *const u16;
            if pointer.is_null() {
                return None;
            }
            let max = GlobalSize(memory) / 2;
            let length = (0..max).take_while(|&i| *pointer.add(i) != 0).count();
            let text = std::slice::from_raw_parts(pointer, length).to_vec();
            let _ = GlobalUnlock(memory);
            Some(text)
        }
    }

    /// Replace the clipboard with `text`, marked so clipboard history (Win+V) and cloud
    /// clipboard sync skip it.
    fn set_text(&self, text: &[u16]) -> Result<()> {
        unsafe {
            EmptyClipboard()?;
            let bytes = (text.len() + 1) * 2;
            let memory = GlobalAlloc(GMEM_MOVEABLE, bytes)?;
            let pointer = GlobalLock(memory) as *mut u16;
            if pointer.is_null() {
                return Err(anyhow!("Could not lock clipboard memory"));
            }
            std::ptr::copy_nonoverlapping(text.as_ptr(), pointer, text.len());
            *pointer.add(text.len()) = 0;
            let _ = GlobalUnlock(memory);
            SetClipboardData(CF_UNICODETEXT.0 as u32, Some(HANDLE(memory.0)))?;

            let exclude = RegisterClipboardFormatW(w!("ExcludeClipboardContentFromMonitorProcessing"));
            if exclude != 0 {
                if let Ok(flag) = GlobalAlloc(GMEM_MOVEABLE, 4) {
                    let _ = SetClipboardData(exclude, Some(HANDLE(flag.0)));
                }
            }
            Ok(())
        }
    }
}

impl Drop for Clipboard {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseClipboard();
        }
    }
}

/// Paste `text` with Ctrl+V. When `restore` is set, the previous clipboard text is put back
/// after `restore_delay` (the target app reads the clipboard asynchronously). Only text is
/// restored; images or files on the clipboard are replaced.
pub fn paste(text: &str, restore: bool, restore_delay: Duration) -> Result<()> {
    let wide: Vec<u16> = text.encode_utf16().collect();
    let previous = {
        let clipboard = Clipboard::open()?;
        let previous = if restore { clipboard.text() } else { None };
        clipboard.set_text(&wide)?;
        previous
    };

    wait_for_modifiers_released();
    let none = KEYBD_EVENT_FLAGS(0);
    send(&[
        key_input(VK_CONTROL.0, 0, none),
        key_input(VK_V.0, 0, none),
        key_input(VK_V.0, 0, KEYEVENTF_KEYUP),
        key_input(VK_CONTROL.0, 0, KEYEVENTF_KEYUP),
    ])?;

    if let Some(previous) = previous {
        std::thread::sleep(restore_delay);
        Clipboard::open()?.set_text(&previous)?;
    }
    Ok(())
}

/// Type `text` as Unicode keystrokes (no clipboard). Slower for long text and some apps
/// (remote desktops, games) ignore it, but it never touches the clipboard.
pub fn type_text(text: &str) -> Result<()> {
    wait_for_modifiers_released();
    let mut inputs = Vec::with_capacity(text.len() * 2);
    for unit in text.encode_utf16() {
        inputs.push(key_input(0, unit, KEYEVENTF_UNICODE));
        inputs.push(key_input(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP));
    }
    for chunk in inputs.chunks(200) {
        send(chunk)?;
    }
    Ok(())
}
