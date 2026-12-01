use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde::Serialize;
use tauri::{command, AppHandle, Runtime};
use tauri_plugin_store::StoreExt;

use super::ScreenSettings;

const SETTINGS_STORE: &str = "store.json";
const SETTINGS_KEY: &str = "screenRecording";

static SETTINGS: Mutex<Option<ScreenSettings>> = Mutex::new(None);
/// "Record + screen" from the meeting prompt: record the screen for the next recording only.
static ONE_SHOT: AtomicBool = AtomicBool::new(false);

pub fn current_settings() -> ScreenSettings {
    SETTINGS.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

/// Record the screen with the next meeting recording even if the setting is off.
pub fn request_for_next_recording() {
    ONE_SHOT.store(true, Ordering::SeqCst);
}

/// Screen recording needs Windows and the bundled ffmpeg.
pub fn available() -> bool {
    cfg!(windows) && crate::audio::ffmpeg::find_ffmpeg_path().is_some()
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScreenStatus {
    pub supported: bool,
    pub settings: ScreenSettings,
    pub displays: u32,
    pub recording: bool,
    /// Encoder used by the last screen recording this session, if any.
    pub encoder: Option<String>,
}

fn status<R: Runtime>(app: &AppHandle<R>) -> ScreenStatus {
    use tauri::Manager;
    let displays = app
        .get_webview_window("main")
        .and_then(|w| w.available_monitors().ok())
        .map_or(1, |m| m.len().max(1) as u32);
    #[cfg(windows)]
    let (recording, encoder) = (super::recorder::is_recording(), super::recorder::last_encoder().map(|e| e.name().to_string()));
    #[cfg(not(windows))]
    let (recording, encoder) = (false, None);
    ScreenStatus { supported: available(), settings: current_settings(), displays, recording, encoder }
}

/// Called during app setup: load settings and follow the meeting recording's start, pause,
/// resume and stop events.
pub fn init<R: Runtime>(app: &AppHandle<R>) {
    let settings: ScreenSettings = app
        .store(SETTINGS_STORE)
        .ok()
        .and_then(|store| store.get(SETTINGS_KEY))
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default();
    *SETTINGS.lock().unwrap_or_else(|e| e.into_inner()) = Some(settings);

    #[cfg(windows)]
    {
        use tauri::{Emitter, Listener};
        let start_app = app.clone();
        app.listen("recording-started", move |_| {
            let started = std::time::Instant::now();
            let wanted = current_settings().enabled || ONE_SHOT.swap(false, Ordering::SeqCst);
            if !wanted || !available() {
                return;
            }
            let app = start_app.clone();
            tauri::async_runtime::spawn(async move {
                let dir = match crate::audio::recording_commands::get_meeting_folder_path().await {
                    Ok(Some(folder)) => std::path::PathBuf::from(folder),
                    _ => {
                        use tauri::Manager;
                        match app.path().app_data_dir() {
                            Ok(data) => data.join("screen-recordings"),
                            Err(_) => return,
                        }
                    }
                };
                let settings = current_settings();
                let result = tauri::async_runtime::spawn_blocking(move || super::recorder::start(settings, dir, started)).await;
                match result {
                    Ok(Ok(_)) => {}
                    Ok(Err(error)) => {
                        log::error!("Screen recording could not start: {}", error);
                        let _ = app.emit("screen-recording-error", error.to_string());
                    }
                    Err(error) => log::error!("Screen recording task failed: {}", error),
                }
                let _ = app.emit("screen-recording-changed", ());
            });
        });
        app.listen("recording-paused", |_| {
            tauri::async_runtime::spawn_blocking(super::recorder::pause);
        });
        app.listen("recording-resumed", |_| {
            tauri::async_runtime::spawn_blocking(super::recorder::resume);
        });
        let stop_app = app.clone();
        app.listen("recording-stopped", move |event| {
            if !super::recorder::is_recording() {
                return;
            }
            let folder = serde_json::from_str::<serde_json::Value>(event.payload())
                .ok()
                .and_then(|v| v.get("folder_path").and_then(|f| f.as_str()).map(std::path::PathBuf::from));
            let app = stop_app.clone();
            tauri::async_runtime::spawn(async move {
                match tauri::async_runtime::spawn_blocking(move || super::recorder::stop(folder)).await {
                    Ok(Ok(Some(path))) => {
                        let _ = app.emit("screen-recording-saved", path.to_string_lossy().to_string());
                    }
                    Ok(Ok(None)) => {}
                    Ok(Err(error)) => {
                        log::error!("Screen recording could not be saved: {}", error);
                        let _ = app.emit("screen-recording-error", error.to_string());
                    }
                    Err(error) => log::error!("Screen recording task failed: {}", error),
                }
                let _ = app.emit("screen-recording-changed", ());
            });
        });
    }
}

#[command]
pub async fn screen_recording_get_status<R: Runtime>(app: AppHandle<R>) -> Result<ScreenStatus, String> {
    Ok(status(&app))
}

#[command]
pub async fn screen_recording_set_settings<R: Runtime>(
    app: AppHandle<R>,
    settings: ScreenSettings,
) -> Result<ScreenStatus, String> {
    let store = app.store(SETTINGS_STORE).map_err(|e| e.to_string())?;
    store.set(SETTINGS_KEY, serde_json::to_value(&settings).map_err(|e| e.to_string())?);
    store.save().map_err(|e| e.to_string())?;
    *SETTINGS.lock().unwrap_or_else(|e| e.into_inner()) = Some(settings);
    Ok(status(&app))
}

/// Path of the screen recording in a meeting folder, if there is one.
#[command]
pub async fn screen_recording_find(folder: String) -> Result<Option<String>, String> {
    #[cfg(windows)]
    {
        Ok(super::recorder::find(std::path::Path::new(&folder)).map(|p| p.to_string_lossy().to_string()))
    }
    #[cfg(not(windows))]
    {
        let _ = folder;
        Ok(None)
    }
}

/// Open a meeting's screen recording in the default video player.
#[command]
pub async fn screen_recording_open(folder: String) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let path = super::recorder::find(std::path::Path::new(&folder)).ok_or("No screen recording in this meeting")?;
        std::process::Command::new("explorer.exe")
            .arg(&path)
            .creation_flags(0x0800_0000)
            .spawn()
            .map_err(|e| format!("Could not open the video: {}", e))?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = folder;
        Err("Screen recording is only available on Windows".into())
    }
}
