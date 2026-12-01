//! Hold-to-dictate: hold a hotkey anywhere in Windows, speak, release, and the transcript is
//! pasted into the focused app. Uses the same Parakeet engine (and NPU) as meeting
//! transcription, so no second speech model is loaded.
//!
//! Windows only; on other platforms the settings exist but dictation reports "unsupported".

pub mod commands;

#[cfg(windows)]
pub mod autostart;
#[cfg(windows)]
mod hotkey;
#[cfg(windows)]
mod inject;
#[cfg(windows)]
mod mic;
#[cfg(windows)]
mod overlay;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Record while the key is held.
    #[default]
    Hold,
    /// Press once to start, again to stop.
    Toggle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Injection {
    /// Put the text on the clipboard and press Ctrl+V (fast, works almost everywhere).
    #[default]
    Paste,
    /// Type the text as keystrokes (never touches the clipboard).
    Type,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum OverlayPosition {
    #[default]
    Top,
    Bottom,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DictationSettings {
    pub enabled: bool,
    /// One of `hotkey::SUPPORTED_KEYS` ids.
    pub hotkey: String,
    pub mode: Mode,
    pub injection: Injection,
    /// Put the previous clipboard text back after pasting.
    pub restore_clipboard: bool,
    /// How long the target app gets to read the clipboard before it is restored.
    pub restore_delay_ms: u32,
    /// Append a space so consecutive dictations do not run together.
    pub trailing_space: bool,
    /// Presses shorter than this are ignored (accidental taps).
    pub min_duration_ms: u32,
    /// Keep the microphone open between dictations: no start-up delay and 0.3 s of pre-roll,
    /// but Windows shows the microphone as in use all the time.
    pub keep_mic_open: bool,
    /// Microphone name; `None` = Windows default.
    pub input_device: Option<String>,
    pub overlay: bool,
    pub overlay_position: OverlayPosition,
}

impl Default for DictationSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            hotkey: "copilot".into(),
            mode: Mode::Hold,
            injection: Injection::Paste,
            restore_clipboard: true,
            restore_delay_ms: 250,
            trailing_space: true,
            min_duration_ms: 300,
            keep_mic_open: false,
            input_device: None,
            overlay: true,
            overlay_position: OverlayPosition::Top,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DictationState {
    #[default]
    Off,
    Idle,
    Listening,
    Transcribing,
}

/// The last finished dictation, for the settings page.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LastDictation {
    pub audio_ms: u64,
    /// From key release to text inserted.
    pub latency_ms: u64,
    pub text: String,
}

#[derive(Debug, Clone, Default)]
struct Status {
    state: DictationState,
    last: Option<LastDictation>,
    last_error: Option<String>,
}

static STATUS: Mutex<Status> = Mutex::new(Status {
    state: DictationState::Off,
    last: None,
    last_error: None,
});
static ENABLED: AtomicBool = AtomicBool::new(false);

/// While dictation is on, keep the Parakeet model loaded after recordings and imports so
/// the hotkey responds instantly.
pub fn keeps_model_loaded() -> bool {
    ENABLED.load(Ordering::SeqCst)
}

fn status_snapshot() -> Status {
    STATUS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn update_status(change: impl FnOnce(&mut Status)) {
    change(&mut STATUS.lock().unwrap_or_else(|e| e.into_inner()));
}

/// Final text to insert: trimmed, optionally followed by a space; `None` if nothing was said.
fn finish_text(raw: &str, trailing_space: bool) -> Option<String> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    Some(if trailing_space { format!("{} ", text) } else { text.to_string() })
}

#[cfg(windows)]
mod worker {
    use super::*;
    use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
    use std::time::{Duration, Instant};

    use tauri::{AppHandle, Emitter, Runtime};

    use super::hotkey::{self, KeyEvent};
    use super::mic::Mic;
    use super::overlay::{self, OverlayState};

    /// Test mode: `MEETILY_DICTATION_TEST=1` plus `MEETILY_DICTATION_TEST_WAV=<file>` replaces
    /// the microphone recording with that file (16 kHz mono after decoding).
    fn test_audio() -> Option<Vec<f32>> {
        if std::env::var("MEETILY_DICTATION_TEST").as_deref() != Ok("1") {
            return None;
        }
        let path = std::env::var("MEETILY_DICTATION_TEST_WAV").ok()?;
        match crate::audio::decoder::decode_audio_file(std::path::Path::new(&path)) {
            Ok(decoded) => Some(decoded.to_whisper_format()),
            Err(error) => {
                log::warn!("Dictation test audio {} unreadable: {}", path, error);
                None
            }
        }
    }

    /// Longest single dictation; longer holds are cut off and transcribed.
    const MAX_DICTATION: Duration = Duration::from_secs(120);

    pub(super) fn emit_status<R: Runtime>(app: &AppHandle<R>) {
        let _ = app.emit("dictation-status-changed", ());
    }

    fn set_state<R: Runtime>(app: &AppHandle<R>, state: DictationState) {
        update_status(|s| s.state = state);
        emit_status(app);
    }

    fn report_error<R: Runtime>(app: &AppHandle<R>, settings: &DictationSettings, message: String) {
        log::warn!("Dictation: {}", message);
        update_status(|s| s.last_error = Some(message.clone()));
        emit_status(app);
        if settings.overlay {
            overlay::show(app, OverlayState::Error, 0.0, &message, settings.overlay_position == OverlayPosition::Top);
            let app = app.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(3));
                if status_snapshot().state != DictationState::Listening {
                    overlay::hide(&app);
                }
            });
        }
    }

    /// Load the Parakeet model (if needed) and transcribe 16 kHz mono audio.
    pub(super) async fn transcribe<R: Runtime>(app: &AppHandle<R>, samples: Vec<f32>) -> Result<String, String> {
        ensure_model(app).await?;
        let engine = crate::parakeet_engine::commands::PARAKEET_ENGINE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or("Speech engine is not initialized")?;
        engine.transcribe_audio(samples).await.map_err(|e| e.to_string())
    }

    pub(super) async fn ensure_model<R: Runtime>(app: &AppHandle<R>) -> Result<String, String> {
        use tauri::Manager;
        // The database (which holds the transcription settings) is registered asynchronously
        // during start-up; wait for it rather than panicking in `app.state()`.
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.try_state::<crate::state::AppState>().is_none() {
            if Instant::now() > deadline {
                return Err("Meetily is still starting up".into());
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        crate::parakeet_engine::commands::parakeet_init().await?;
        crate::parakeet_engine::commands::parakeet_validate_model_ready_with_config(app)
            .await
            .map_err(|e| format!("No Parakeet model available for dictation: {}", e))
    }

    fn deliver<R: Runtime>(app: AppHandle<R>, settings: DictationSettings, samples: Vec<f32>, sample_rate: u32, released: Instant) {
        let audio_ms = (samples.len() as u64 * 1000) / sample_rate.max(1) as u64;
        tauri::async_runtime::spawn(async move {
            let samples = if sample_rate == 16_000 {
                samples
            } else {
                match crate::audio::audio_processing::resample(&samples, sample_rate, 16_000) {
                    Ok(resampled) => resampled,
                    Err(error) => {
                        report_error(&app, &settings, format!("Resampling failed: {}", error));
                        set_state(&app, DictationState::Idle);
                        return;
                    }
                }
            };
            let result = transcribe(&app, samples).await;
            let still_listening = status_snapshot().state == DictationState::Listening;
            match result {
                Ok(raw) => {
                    if !still_listening && settings.overlay {
                        overlay::hide(&app);
                    }
                    if let Some(text) = finish_text(&raw, settings.trailing_space) {
                        let inject_settings = settings.clone();
                        let inject_text = text.clone();
                        let injected = tauri::async_runtime::spawn_blocking(move || match inject_settings.injection {
                            Injection::Paste => inject::paste(
                                &inject_text,
                                inject_settings.restore_clipboard,
                                Duration::from_millis(inject_settings.restore_delay_ms as u64),
                            ),
                            Injection::Type => inject::type_text(&inject_text),
                        })
                        .await;
                        match injected {
                            Ok(Ok(())) => {
                                let latency_ms = released.elapsed().as_millis() as u64;
                                log::info!(
                                    "Dictation: {} ms of audio -> {} chars, inserted {} ms after release",
                                    audio_ms,
                                    text.len(),
                                    latency_ms
                                );
                                update_status(|s| {
                                    s.last = Some(LastDictation { audio_ms, latency_ms, text: text.trim_end().to_string() });
                                    s.last_error = None;
                                });
                            }
                            Ok(Err(error)) => report_error(&app, &settings, format!("Could not insert text: {}", error)),
                            Err(error) => report_error(&app, &settings, format!("Could not insert text: {}", error)),
                        }
                    } else {
                        log::info!("Dictation: no speech recognized in {} ms of audio", audio_ms);
                    }
                }
                Err(error) => report_error(&app, &settings, error),
            }
            if !still_listening {
                set_state(&app, DictationState::Idle);
            }
        });
    }

    pub(super) fn run<R: Runtime>(app: AppHandle<R>, settings: DictationSettings, events: Receiver<KeyEvent>) {
        let at_top = settings.overlay_position == OverlayPosition::Top;
        let open_mic = || Mic::open(settings.input_device.as_deref());
        let mut mic: Option<Mic> = None;
        if settings.keep_mic_open {
            match open_mic() {
                Ok(m) => mic = Some(m),
                Err(error) => log::warn!("Dictation: microphone not available yet: {}", error),
            }
        }
        let mut listening_since: Option<Instant> = None;
        let mut last_reopen_attempt = Instant::now();

        let start = |mic: &mut Option<Mic>, listening_since: &mut Option<Instant>| {
            if mic.as_ref().map_or(true, |m| m.failed()) {
                *mic = None;
                match open_mic() {
                    Ok(m) => *mic = Some(m),
                    Err(error) => {
                        report_error(&app, &settings, format!("Microphone unavailable: {}", error));
                        return;
                    }
                }
            }
            if let Some(m) = mic.as_ref() {
                m.begin();
                *listening_since = Some(Instant::now());
                set_state(&app, DictationState::Listening);
                if settings.overlay {
                    overlay::show(&app, OverlayState::Listening, 0.0, "", at_top);
                }
            }
        };

        let finish = |mic: &mut Option<Mic>, listening_since: &mut Option<Instant>, keep: bool| {
            let Some(since) = listening_since.take() else { return };
            let Some(m) = mic.as_ref() else { return };
            let (samples, sample_rate) = match test_audio() {
                Some(audio) => {
                    m.finish();
                    (audio, 16_000)
                }
                None => (m.finish(), m.sample_rate),
            };
            if !settings.keep_mic_open {
                *mic = None;
            }
            let held = since.elapsed();
            if !keep || held < Duration::from_millis(settings.min_duration_ms as u64) || samples.is_empty() {
                if settings.overlay {
                    overlay::hide(&app);
                }
                set_state(&app, DictationState::Idle);
                return;
            }
            set_state(&app, DictationState::Transcribing);
            if settings.overlay {
                overlay::show(&app, OverlayState::Transcribing, 0.0, "", at_top);
            }
            deliver(app.clone(), settings.clone(), samples, sample_rate, Instant::now());
        };

        loop {
            let timeout = if listening_since.is_some() { Duration::from_millis(50) } else { Duration::from_secs(2) };
            match events.recv_timeout(timeout) {
                Ok(KeyEvent::Pressed) => match (settings.mode, listening_since.is_some()) {
                    (Mode::Toggle, true) => finish(&mut mic, &mut listening_since, true),
                    (_, false) => start(&mut mic, &mut listening_since),
                    (Mode::Hold, true) => {}
                },
                Ok(KeyEvent::Released) => {
                    if settings.mode == Mode::Hold {
                        finish(&mut mic, &mut listening_since, true);
                    }
                }
                Ok(KeyEvent::Cancelled) => {
                    if settings.mode == Mode::Hold {
                        finish(&mut mic, &mut listening_since, false);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(since) = listening_since {
                        if let Some(m) = mic.as_ref() {
                            if settings.overlay {
                                overlay::level(&app, m.level());
                            }
                        }
                        if since.elapsed() > MAX_DICTATION {
                            finish(&mut mic, &mut listening_since, true);
                        }
                    } else if settings.keep_mic_open
                        && mic.as_ref().map_or(true, |m| m.failed())
                        && last_reopen_attempt.elapsed() > Duration::from_secs(10)
                    {
                        // Device unplugged or default changed: reopen in the background.
                        last_reopen_attempt = Instant::now();
                        mic = open_mic().ok();
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        if listening_since.is_some() && settings.overlay {
            overlay::hide(&app);
        }
    }

    static WORKER: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);

    /// Stop any running dictation, then start it again with `settings` if enabled.
    pub(super) fn apply<R: Runtime>(app: &AppHandle<R>, settings: &DictationSettings) -> Result<(), String> {
        hotkey::stop(); // drops the event sender, which ends the worker loop
        if let Some(handle) = WORKER.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
        ENABLED.store(false, Ordering::SeqCst);
        update_status(|s| s.state = DictationState::Off);

        if !settings.enabled {
            overlay::hide(app);
            emit_status(app);
            return Ok(());
        }
        let binding = hotkey::binding_for(&settings.hotkey)
            .ok_or_else(|| format!("Unknown dictation key '{}'", settings.hotkey))?;
        let (sender, receiver) = channel();
        hotkey::start(binding, sender).map_err(|e| e.to_string())?;

        let worker_app = app.clone();
        let worker_settings = settings.clone();
        let handle = std::thread::Builder::new()
            .name("dictation".into())
            .spawn(move || run(worker_app, worker_settings, receiver))
            .map_err(|e| e.to_string())?;
        *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        ENABLED.store(true, Ordering::SeqCst);
        update_status(|s| {
            s.state = DictationState::Idle;
            s.last_error = None;
        });
        if settings.overlay {
            overlay::prepare(app);
        }
        emit_status(app);

        // Warm the model so the first dictation is instant.
        let app = app.clone();
        tauri::async_runtime::spawn(async move {
            if let Err(error) = ensure_model(&app).await {
                log::warn!("Dictation: {}", error);
                update_status(|s| s.last_error = Some(error));
                emit_status(&app);
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finish_text_trims_and_spaces() {
        assert_eq!(finish_text("  hello world ", true).as_deref(), Some("hello world "));
        assert_eq!(finish_text("hello", false).as_deref(), Some("hello"));
        assert_eq!(finish_text("   ", true), None);
    }

    #[test]
    fn settings_fill_missing_fields_with_defaults() {
        let settings: DictationSettings = serde_json::from_str(r#"{"enabled":true,"mode":"toggle"}"#).unwrap();
        assert!(settings.enabled);
        assert_eq!(settings.mode, Mode::Toggle);
        assert_eq!(settings.hotkey, "copilot");
        assert_eq!(settings.restore_delay_ms, 250);
    }
}
