use serde::Serialize;
use tauri::{command, AppHandle, Runtime};
use tauri_plugin_store::StoreExt;

use super::{status_snapshot, DictationSettings, DictationState, LastDictation};

const SETTINGS_STORE: &str = "store.json";
const SETTINGS_KEY: &str = "dictationSettings";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HotkeyOption {
    pub id: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DictationStatus {
    /// False on platforms without dictation support (everything but Windows for now).
    pub supported: bool,
    pub state: DictationState,
    pub hotkeys: Vec<HotkeyOption>,
    pub start_at_login: bool,
    pub last: Option<LastDictation>,
    pub last_error: Option<String>,
}

pub fn load_settings<R: Runtime>(app: &AppHandle<R>) -> DictationSettings {
    app.store(SETTINGS_STORE)
        .ok()
        .and_then(|store| store.get(SETTINGS_KEY))
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default()
}

fn save_settings<R: Runtime>(app: &AppHandle<R>, settings: &DictationSettings) -> Result<(), String> {
    let store = app.store(SETTINGS_STORE).map_err(|e| e.to_string())?;
    store.set(SETTINGS_KEY, serde_json::to_value(settings).map_err(|e| e.to_string())?);
    store.save().map_err(|e| e.to_string())
}

fn status() -> DictationStatus {
    let snapshot = status_snapshot();
    #[cfg(windows)]
    let (supported, hotkeys, start_at_login) = (
        true,
        super::hotkey::SUPPORTED_KEYS
            .iter()
            .map(|(id, label)| HotkeyOption { id: id.to_string(), label: label.to_string() })
            .collect(),
        super::autostart::is_enabled(),
    );
    #[cfg(not(windows))]
    let (supported, hotkeys, start_at_login) = (false, Vec::new(), false);
    DictationStatus {
        supported,
        state: snapshot.state,
        hotkeys,
        start_at_login,
        last: snapshot.last,
        last_error: snapshot.last_error,
    }
}

fn apply<R: Runtime>(app: &AppHandle<R>, settings: &DictationSettings) -> Result<(), String> {
    #[cfg(windows)]
    {
        super::worker::apply(app, settings)
    }
    #[cfg(not(windows))]
    {
        let _ = app;
        if settings.enabled {
            Err("Dictation is currently only available on Windows".into())
        } else {
            Ok(())
        }
    }
}

/// Called during app setup: start dictation if the user turned it on.
pub fn init<R: Runtime>(app: &AppHandle<R>) {
    let settings = load_settings(app);
    #[cfg(windows)]
    if super::autostart::is_enabled() {
        // Keep the sign-in entry pointing at this executable (it moves on reinstall).
        if let Err(error) = super::autostart::set_enabled(true) {
            log::warn!("{}", error);
        }
    }
    if settings.enabled {
        if let Err(error) = apply(app, &settings) {
            log::error!("Failed to start dictation: {}", error);
            super::update_status(|s| s.last_error = Some(error));
        }
    }
}

#[command]
pub async fn dictation_get_settings<R: Runtime>(app: AppHandle<R>) -> Result<DictationSettings, String> {
    Ok(load_settings(&app))
}

#[command]
pub async fn dictation_set_settings<R: Runtime>(
    app: AppHandle<R>,
    settings: DictationSettings,
) -> Result<DictationStatus, String> {
    // Joining the old worker can block briefly; keep it off the async runtime.
    let apply_app = app.clone();
    let apply_settings = settings.clone();
    tauri::async_runtime::spawn_blocking(move || apply(&apply_app, &apply_settings))
        .await
        .map_err(|e| e.to_string())??;
    save_settings(&app, &settings)?;
    Ok(status())
}

#[command]
pub async fn dictation_get_status() -> Result<DictationStatus, String> {
    Ok(status())
}

#[command]
pub async fn dictation_set_start_at_login(enabled: bool) -> Result<DictationStatus, String> {
    #[cfg(windows)]
    super::autostart::set_enabled(enabled).map_err(|e| e.to_string())?;
    #[cfg(not(windows))]
    if enabled {
        return Err("Start at sign-in is currently only available on Windows".into());
    }
    Ok(status())
}
