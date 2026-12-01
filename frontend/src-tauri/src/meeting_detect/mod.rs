//! Meeting detection: notice when a meeting app (Zoom, Teams, Google Meet, ...) starts using
//! the microphone, then offer to record it (or start recording automatically), and stop
//! when the call ends.
//!
//! Windows only: detection reads the per-app microphone usage Windows already records.

pub mod apps;
pub mod commands;
#[cfg(windows)]
mod probe;
#[cfg(windows)]
mod prompt;

use std::collections::HashMap;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DetectionMode {
    Off,
    /// Show a small prompt: Record / Not now.
    #[default]
    Ask,
    /// Start recording right away (with a notification).
    Auto,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct DetectionSettings {
    pub mode: DetectionMode,
    /// Stop recordings that detection started once the meeting app releases the microphone.
    pub auto_stop: bool,
    /// Per-app switches keyed by `apps::MeetingApp::id`; missing apps use their default.
    pub apps: HashMap<String, bool>,
}

impl Default for DetectionSettings {
    fn default() -> Self {
        Self { mode: DetectionMode::Ask, auto_stop: true, apps: HashMap::new() }
    }
}

impl DetectionSettings {
    pub fn app_enabled(&self, app: &apps::MeetingApp) -> bool {
        self.apps.get(app.id).copied().unwrap_or_else(|| apps::enabled_by_default(app))
    }
}

/// What the detector is doing, shared between the polling loop and the prompt's buttons.
#[derive(Debug, Default)]
struct DetectorState {
    /// Meeting apps with an ongoing call, from the last poll.
    active: Vec<apps::MeetingApp>,
    /// Calls the user said "Not now" to (cleared when that call ends).
    dismissed: Vec<&'static str>,
    /// The call the prompt is currently asking about.
    prompting: Option<apps::MeetingApp>,
    /// The call whose recording detection started (for auto-stop).
    recording_for: Option<apps::MeetingApp>,
    /// When that recording was requested (the frontend needs a few seconds to start it).
    requested_at: Option<std::time::Instant>,
}

static STATE: Mutex<Option<DetectorState>> = Mutex::new(None);

fn with_state<T>(f: impl FnOnce(&mut DetectorState) -> T) -> T {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(guard.get_or_insert_with(DetectorState::default))
}

/// Meeting apps currently in a call (for the settings page).
pub fn active_calls() -> Vec<apps::MeetingApp> {
    with_state(|s| s.active.clone())
}

#[cfg(windows)]
pub mod detector {
    use super::*;
    use std::time::{Duration, Instant};
    use tauri::{AppHandle, Emitter, Manager, Runtime};

    const POLL: Duration = Duration::from_secs(3);
    /// The meeting app must release the microphone this long before we call the meeting over
    /// (rides out device switches and brief reconnects).
    const END_GRACE: Duration = Duration::from_secs(20);
    /// How long a requested recording may take to actually start.
    const START_GRACE: Duration = Duration::from_secs(30);

    fn current_calls(settings: &DetectionSettings) -> Vec<apps::MeetingApp> {
        let users = probe::microphone_users();
        let any_browser = users.iter().any(|u| apps::classify(u, &[]) == Some(apps::BROWSER));
        let titles = if any_browser { probe::window_titles() } else { HashMap::new() };
        let mut calls = Vec::new();
        for user in users {
            let window_titles = titles.get(&user).map(Vec::as_slice).unwrap_or(&[]);
            if let Some(app) = apps::classify(&user, window_titles) {
                if settings.app_enabled(&app) && !calls.contains(&app) {
                    calls.push(app);
                }
            }
        }
        calls
    }

    /// Start a recording the same way the tray and sidebar do.
    pub fn start_recording<R: Runtime>(app: &AppHandle<R>, meeting: apps::MeetingApp) {
        log::info!("Meeting detection: starting recording for {}", meeting.name);
        with_state(|s| {
            s.recording_for = Some(meeting);
            s.requested_at = Some(Instant::now());
            s.prompting = None;
        });
        if let Some(window) = app.get_webview_window("main") {
            let _ = window.eval(
                "if (window.location.pathname === '/') { window.dispatchEvent(new CustomEvent('start-recording-from-sidebar')); } \
                 else { sessionStorage.setItem('autoStartRecording', 'true'); window.location.assign('/'); }",
            );
        }
        let _ = app.emit("meeting-detection-changed", ());
    }

    async fn stop_recording<R: Runtime>(app: &AppHandle<R>, meeting: apps::MeetingApp) {
        log::info!("Meeting detection: {} call ended, stopping recording", meeting.name);
        let Ok(data_dir) = app.path().app_data_dir() else { return };
        let timestamp = chrono::Local::now().format("%Y-%m-%dT%H-%M-%S").to_string();
        let save_path = data_dir.join(format!("recording-{}.wav", timestamp));
        let result = crate::audio::recording_commands::stop_recording(
            app.clone(),
            crate::audio::recording_commands::RecordingArgs { save_path: save_path.to_string_lossy().to_string() },
        )
        .await;
        match result {
            Ok(crate::audio::recording_commands::StopOutcome::Stopped) => {
                let _ = app.emit("recording-stop-complete", true);
            }
            Ok(_) => {}
            Err(error) => log::error!("Meeting detection: failed to stop recording: {}", error),
        }
    }

    pub fn spawn<R: Runtime>(app: AppHandle<R>) {
        tauri::async_runtime::spawn(async move {
            let mut call_gone_since: Option<Instant> = None;
            loop {
                tokio::time::sleep(POLL).await;
                let settings = super::commands::current_settings();
                if settings.mode == DetectionMode::Off {
                    if with_state(|s| s.prompting.take()).is_some() {
                        prompt::close(&app);
                    }
                    continue;
                }
                let probe_settings = settings.clone();
                let Ok(calls) = tauri::async_runtime::spawn_blocking(move || current_calls(&probe_settings)).await else {
                    continue;
                };
                let recording = crate::audio::recording_commands::is_recording().await;

                let (changed, to_prompt, to_start, close_prompt, recording_for) = with_state(|s| {
                    let changed = s.active != calls;
                    s.active = calls.clone();
                    s.dismissed.retain(|id| calls.iter().any(|c| c.id == *id));
                    let starting = s.requested_at.map_or(false, |t| t.elapsed() < START_GRACE);
                    if recording {
                        s.requested_at = None;
                    } else if s.recording_for.is_some() && !starting {
                        // The user stopped the recording (or it failed to start): stop tracking it and
                        // do not ask again about this call.
                        if let Some(meeting) = s.recording_for.take() {
                            s.dismissed.push(meeting.id);
                        }
                        s.requested_at = None;
                    }
                    let close_prompt = match s.prompting {
                        Some(p) if recording || !calls.contains(&p) => {
                            s.prompting = None;
                            true
                        }
                        _ => false,
                    };
                    let candidate = (!recording && s.prompting.is_none() && s.recording_for.is_none())
                        .then(|| calls.iter().copied().find(|c| !s.dismissed.contains(&c.id)))
                        .flatten();
                    let (to_prompt, to_start) = match (settings.mode, candidate) {
                        (DetectionMode::Ask, Some(c)) => {
                            s.prompting = Some(c);
                            (Some(c), None)
                        }
                        (DetectionMode::Auto, Some(c)) => (None, Some(c)),
                        _ => (None, None),
                    };
                    (changed, to_prompt, to_start, close_prompt, s.recording_for)
                });

                if close_prompt {
                    prompt::close(&app);
                }
                if let Some(meeting) = to_prompt {
                    log::info!("Meeting detection: {} call detected, asking to record", meeting.name);
                    prompt::show(&app, meeting);
                }
                if let Some(meeting) = to_start {
                    // The frontend shows its usual "recording started" notification.
                    start_recording(&app, meeting);
                }

                // Auto-stop when the call that we started recording for ends.
                match recording_for {
                    Some(meeting) if recording && settings.auto_stop && !calls.contains(&meeting) => {
                        let since = *call_gone_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= END_GRACE {
                            call_gone_since = None;
                            with_state(|s| s.recording_for = None);
                            stop_recording(&app, meeting).await;
                        }
                    }
                    _ => call_gone_since = None,
                }

                if changed {
                    let _ = app.emit("meeting-detection-changed", ());
                }
            }
        });
    }

    /// The prompt's buttons.
    pub fn respond<R: Runtime>(app: &AppHandle<R>, action: &str) {
        let meeting = with_state(|s| s.prompting.take());
        prompt::close(app);
        let Some(meeting) = meeting else { return };
        match action {
            "record" => start_recording(app, meeting),
            "record_screen" => {
                crate::screen_record::commands::request_for_next_recording();
                start_recording(app, meeting);
            }
            _ => {
                log::info!("Meeting detection: user declined recording {}", meeting.name);
                with_state(|s| s.dismissed.push(meeting.id));
            }
        }
    }
}
