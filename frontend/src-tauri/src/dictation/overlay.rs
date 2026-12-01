//! Small always-on-top "pill" that shows dictation state. It never takes keyboard focus, so
//! the text still lands in the app the user was typing in.

use tauri::{AppHandle, LogicalPosition, LogicalSize, Manager, Runtime, WebviewUrl, WebviewWindowBuilder};
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{
    GetWindowLongPtrW, SetWindowLongPtrW, SetWindowPos, GWL_EXSTYLE, HWND_TOPMOST,
    SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT,
};

const LABEL: &str = "dictation-overlay";
const WIDTH: f64 = 240.0;
const HEIGHT: f64 = 48.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayState {
    Listening,
    Transcribing,
    Error,
}

fn hwnd<R: Runtime>(window: &tauri::WebviewWindow<R>) -> Option<HWND> {
    window.hwnd().ok().map(|h| HWND(h.0 as _))
}

fn ensure_window<R: Runtime>(app: &AppHandle<R>) -> Option<tauri::WebviewWindow<R>> {
    if let Some(window) = app.get_webview_window(LABEL) {
        return Some(window);
    }
    let window = WebviewWindowBuilder::new(app, LABEL, WebviewUrl::App("dictation-overlay.html".into()))
        .title("Meetily dictation")
        .inner_size(WIDTH, HEIGHT)
        .decorations(false)
        .transparent(true)
        .shadow(false)
        .resizable(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focused(false)
        .visible(false)
        .build()
        .map_err(|e| log::warn!("Could not create dictation overlay: {}", e))
        .ok()?;
    if let Some(hwnd) = hwnd(&window) {
        unsafe {
            let style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            let extra = (WS_EX_NOACTIVATE.0 | WS_EX_TOOLWINDOW.0 | WS_EX_TRANSPARENT.0) as isize;
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style | extra);
        }
    }
    Some(window)
}

/// Place the pill at the top ("island") or bottom centre of the monitor under the cursor.
fn position<R: Runtime>(window: &tauri::WebviewWindow<R>, at_top: bool) {
    let monitor = window
        .cursor_position()
        .ok()
        .and_then(|p| window.monitor_from_point(p.x, p.y).ok().flatten())
        .or_else(|| window.primary_monitor().ok().flatten());
    let Some(monitor) = monitor else { return };
    let scale = monitor.scale_factor();
    let area = monitor.work_area();
    let x = area.position.x as f64 / scale + (area.size.width as f64 / scale - WIDTH) / 2.0;
    let y = if at_top {
        area.position.y as f64 / scale + 12.0
    } else {
        area.position.y as f64 / scale + area.size.height as f64 / scale - HEIGHT - 24.0
    };
    let _ = window.set_size(LogicalSize::new(WIDTH, HEIGHT));
    let _ = window.set_position(LogicalPosition::new(x, y));
}

/// Show (or update) the pill. `level` is the microphone peak (0..1) while listening.
pub fn show<R: Runtime>(app: &AppHandle<R>, state: OverlayState, level: f32, message: &str, at_top: bool) {
    let Some(window) = ensure_window(app) else { return };
    let state_name = match state {
        OverlayState::Listening => "listening",
        OverlayState::Transcribing => "transcribing",
        OverlayState::Error => "error",
    };
    let script = format!(
        "window.setDictationState && window.setDictationState({}, {}, {})",
        serde_json::to_string(state_name).unwrap_or_default(),
        level.clamp(0.0, 1.0),
        serde_json::to_string(message).unwrap_or_default()
    );
    let _ = window.eval(&script);
    let visible = window.is_visible().unwrap_or(false);
    if !visible {
        position(&window, at_top);
        // Show through Tauri so WebView2 renders (a raw ShowWindow leaves the webview hidden);
        // WS_EX_NOACTIVATE set at creation keeps keyboard focus in the user's app.
        let _ = window.show();
        if let Some(hwnd) = hwnd(&window) {
            unsafe {
                let _ = SetWindowPos(hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
            }
        }
    }
}

/// Update only the level meter (cheap; called ~20 times a second while listening).
pub fn level<R: Runtime>(app: &AppHandle<R>, level: f32) {
    if let Some(window) = app.get_webview_window(LABEL) {
        let _ = window.eval(&format!(
            "window.setDictationLevel && window.setDictationLevel({})",
            level.clamp(0.0, 1.0)
        ));
    }
}

pub fn hide<R: Runtime>(app: &AppHandle<R>) {
    if let Some(window) = app.get_webview_window(LABEL) {
        let _ = window.hide();
    }
}

/// Create the hidden overlay ahead of time so the first dictation shows it instantly.
pub fn prepare<R: Runtime>(app: &AppHandle<R>) {
    let _ = ensure_window(app);
}
