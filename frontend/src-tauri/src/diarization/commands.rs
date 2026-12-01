use std::path::PathBuf;
use std::sync::Mutex;

use serde::Serialize;
use tauri::{command, AppHandle, Emitter, Manager, Runtime};
use tauri_plugin_store::StoreExt;

use crate::parakeet_engine::EncoderDevice;

const SETTINGS_STORE: &str = "store.json";
const ENABLED_KEY: &str = "speakerDiarizationEnabled";

static MODELS_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

#[derive(Debug, Clone, Serialize)]
pub struct DiarizationStatus {
    pub enabled: bool,
    pub model_downloaded: bool,
    /// Where the speaker model runs; `None` when it is not loaded.
    pub active_device: Option<EncoderDevice>,
}

fn models_dir() -> Result<PathBuf, String> {
    MODELS_DIR
        .lock()
        .unwrap()
        .clone()
        .ok_or_else(|| "Diarization not initialized".to_string())
}

fn is_enabled<R: Runtime>(app: &AppHandle<R>) -> bool {
    app.store(SETTINGS_STORE)
        .ok()
        .and_then(|store| store.get(ENABLED_KEY))
        .and_then(|value| value.as_bool())
        .unwrap_or(false)
}

/// Prefer the NPU unless the user pinned Parakeet to the CPU.
fn prefer_accelerator<R: Runtime>(app: &AppHandle<R>) -> bool {
    app.store(SETTINGS_STORE)
        .ok()
        .and_then(|store| store.get("parakeetDevicePreference"))
        .and_then(|value| value.as_str().map(str::to_owned))
        .map_or(true, |preference| preference != "cpu")
}

async fn load_model(prefer_accelerator: bool) -> Result<(), String> {
    let path = crate::diarization::model_path(&models_dir()?);
    tokio::task::spawn_blocking(move || crate::diarization::load(&path, prefer_accelerator))
        .await
        .map_err(|e| format!("Speaker model load task failed: {}", e))?
        .map_err(|e| format!("Failed to load speaker model: {}", e))
}

/// Called during app setup: remember where models live and load the speaker model in the
/// background if speaker identification is enabled and already downloaded.
pub fn init<R: Runtime>(app: &AppHandle<R>) {
    let Ok(app_data_dir) = app.path().app_data_dir() else {
        return;
    };
    let models_dir = app_data_dir.join("models");
    *MODELS_DIR.lock().unwrap() = Some(models_dir.clone());
    crate::diarization::voices::init(&app_data_dir);

    // Keep each recording's speaker voiceprints with the meeting, so renaming a speaker later
    // can teach the voice library.
    {
        use tauri::Listener;
        app.listen("recording-stopped", |event| {
            let folder = serde_json::from_str::<serde_json::Value>(event.payload())
                .ok()
                .and_then(|v| v.get("folder_path").and_then(|f| f.as_str()).map(std::path::PathBuf::from));
            if let Some(folder) = folder {
                let speakers = crate::diarization::session_speakers();
                if let Err(error) = crate::diarization::voices::save_session(&folder, &speakers) {
                    log::warn!("Could not save speaker voiceprints: {}", error);
                }
            }
        });
    }

    if is_enabled(app) && crate::diarization::is_model_downloaded(&models_dir) {
        let prefer = prefer_accelerator(app);
        tauri::async_runtime::spawn(async move {
            if let Err(error) = load_model(prefer).await {
                log::error!("{}", error);
            }
        });
    }
}

#[command]
pub async fn diarization_get_status<R: Runtime>(app: AppHandle<R>) -> Result<DiarizationStatus, String> {
    Ok(DiarizationStatus {
        enabled: is_enabled(&app),
        model_downloaded: crate::diarization::is_model_downloaded(&models_dir()?),
        active_device: crate::diarization::active_device(),
    })
}

/// Turn speaker identification on (downloading the model once) or off.
#[command]
pub async fn diarization_set_enabled<R: Runtime>(
    app: AppHandle<R>,
    enabled: bool,
) -> Result<DiarizationStatus, String> {
    if enabled {
        let progress_app = app.clone();
        crate::diarization::ensure_model(&models_dir()?, move |done, total| {
            let _ = progress_app.emit(
                "diarization-model-download-progress",
                serde_json::json!({ "downloaded": done, "total": total }),
            );
        })
        .await
        .map_err(|e| format!("Failed to download speaker model: {}", e))?;
        if !crate::diarization::is_loaded() {
            load_model(prefer_accelerator(&app)).await?;
        }
    } else {
        crate::diarization::unload();
    }

    let store = app
        .store(SETTINGS_STORE)
        .map_err(|e| format!("Failed to open settings store: {}", e))?;
    store.set(ENABLED_KEY, serde_json::json!(enabled));
    store
        .save()
        .map_err(|e| format!("Failed to save speaker identification setting: {}", e))?;

    diarization_get_status(app).await
}
