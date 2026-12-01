//! The "Zoom call detected — record it?" card: a small always-on-top window in the bottom-right
//! corner that never takes keyboard focus away from the call. A fresh window is created for
//! each prompt (they are rare), with the app name in its URL so the page renders correctly
//! from its first frame.

use tauri::{AppHandle, LogicalPosition, Manager, Runtime, WebviewUrl, WebviewWindowBuilder};
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{
    GetWindowLongPtrW, SetWindowLongPtrW, SetWindowPos, GWL_EXSTYLE, HWND_TOPMOST, SWP_NOACTIVATE,
    SWP_NOMOVE, SWP_NOSIZE, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
};

use super::apps::MeetingApp;

const LABEL: &str = "meeting-prompt";
const WIDTH: f64 = 360.0;
const HEIGHT: f64 = 132.0;

fn hwnd<R: Runtime>(window: &tauri::WebviewWindow<R>) -> Option<HWND> {
    window.hwnd().ok().map(|h| HWND(h.0 as _))
}

pub fn show<R: Runtime>(app: &AppHandle<R>, meeting: MeetingApp) {
    close(app);
    let screen = super::commands::screen_recording_available();
    let url = format!(
        "meeting-prompt.html?app={}&screen={}",
        meeting.name.replace(' ', "%20"),
        if screen { 1 } else { 0 }
    );
    let window = match WebviewWindowBuilder::new(app, LABEL, WebviewUrl::App(url.into()))
        .title("Meetily")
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
    {
        Ok(window) => window,
        Err(error) => {
            log::warn!("Could not create meeting prompt: {}", error);
            return;
        }
    };
    if let Some(monitor) = window.primary_monitor().ok().flatten() {
        let scale = monitor.scale_factor();
        let area = monitor.work_area();
        let x = (area.position.x as f64 + area.size.width as f64) / scale - WIDTH - 16.0;
        let y = (area.position.y as f64 + area.size.height as f64) / scale - HEIGHT - 16.0;
        let _ = window.set_position(LogicalPosition::new(x, y));
    }
    if let Some(hwnd) = hwnd(&window) {
        unsafe {
            let style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style | (WS_EX_NOACTIVATE.0 | WS_EX_TOOLWINDOW.0) as isize);
        }
    }
    // Show through Tauri so WebView2 renders; WS_EX_NOACTIVATE keeps focus in the call.
    let _ = window.show();
    if let Some(hwnd) = hwnd(&window) {
        unsafe {
            let _ = SetWindowPos(hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
        }
    }
}

pub fn close<R: Runtime>(app: &AppHandle<R>) {
    if let Some(window) = app.get_webview_window(LABEL) {
        let _ = window.destroy();
    }
}
