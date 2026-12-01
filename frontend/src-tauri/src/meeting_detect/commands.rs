use std::sync::Mutex;

use serde::Serialize;
use tauri::{command, AppHandle, Runtime};
use tauri_plugin_store::StoreExt;

use super::{apps, DetectionSettings};

const SETTINGS_STORE: &str = "store.json";
const SETTINGS_KEY: &str = "meetingDetection";

static SETTINGS: Mutex<Option<DetectionSettings>> = Mutex::new(None);

pub fn current_settings() -> DetectionSettings {
    SETTINGS.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

/// Whether the prompt can offer "Record with screen" (set by the screen recorder when present).
pub fn screen_recording_available() -> bool {
    false
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppOption {
    pub id: String,
    pub name: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DetectionStatus {
    pub supported: bool,
    pub settings: DetectionSettings,
    pub apps: Vec<AppOption>,
    /// Meeting apps in a call right now.
    pub active_calls: Vec<String>,
}

fn status() -> DetectionStatus {
    let settings = current_settings();
    DetectionStatus {
        supported: cfg!(windows),
        apps: apps::ALL
            .iter()
            .map(|app| AppOption { id: app.id.into(), name: app.name.into(), enabled: settings.app_enabled(app) })
            .collect(),
        active_calls: super::active_calls().iter().map(|a| a.name.to_string()).collect(),
        settings,
    }
}

/// Called during app setup: load settings and start polling (Windows).
pub fn init<R: Runtime>(app: &AppHandle<R>) {
    let settings: DetectionSettings = app
        .store(SETTINGS_STORE)
        .ok()
        .and_then(|store| store.get(SETTINGS_KEY))
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default();
    log::info!("Meeting detection: {:?}", settings.mode);
    *SETTINGS.lock().unwrap_or_else(|e| e.into_inner()) = Some(settings);
    #[cfg(windows)]
    super::detector::spawn(app.clone());
}

#[command]
pub async fn meeting_detection_get_status() -> Result<DetectionStatus, String> {
    Ok(status())
}

#[command]
pub async fn meeting_detection_set_settings<R: Runtime>(
    app: AppHandle<R>,
    settings: DetectionSettings,
) -> Result<DetectionStatus, String> {
    let store = app.store(SETTINGS_STORE).map_err(|e| e.to_string())?;
    store.set(SETTINGS_KEY, serde_json::to_value(&settings).map_err(|e| e.to_string())?);
    store.save().map_err(|e| e.to_string())?;
    *SETTINGS.lock().unwrap_or_else(|e| e.into_inner()) = Some(settings);
    Ok(status())
}

/// Button pressed on the meeting prompt: "record", "record_screen" or "dismiss".
#[command]
pub async fn meeting_prompt_respond<R: Runtime>(app: AppHandle<R>, action: String) -> Result<(), String> {
    #[cfg(windows)]
    super::detector::respond(&app, &action);
    #[cfg(not(windows))]
    let _ = (app, action);
    Ok(())
}
