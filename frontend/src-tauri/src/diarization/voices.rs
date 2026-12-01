//! Voice library: names the user gave to speakers, with an averaged voiceprint for each, so
//! later recordings label those people by name instead of "Speaker N". Stored locally in
//! `<app data>/voices.json`; voiceprints never leave the device.
//!
//! Each recording also leaves `speakers.json` in its meeting folder (label -> centroid), which
//! is what a rename uses to learn the voice.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Cosine similarity a speaker's centroid must reach to be given a saved name. Stricter than the
/// clustering threshold (0.4): a wrong name is worse than "Speaker 2".
pub const MATCH_THRESHOLD: f32 = 0.5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Voice {
    pub name: String,
    pub embedding: Vec<f32>,
    /// How many meetings contributed to the voiceprint.
    pub samples: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionSpeaker {
    pub label: String,
    pub embedding: Vec<f32>,
}

static LIBRARY_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);
static LIBRARY: Mutex<Vec<Voice>> = Mutex::new(Vec::new());

pub fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= norm);
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

/// Load the library from `<app data>/voices.json` (call once at start-up).
pub fn init(app_data_dir: &Path) {
    let path = app_data_dir.join("voices.json");
    let voices: Vec<Voice> = std::fs::read_to_string(&path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    *LIBRARY.lock().unwrap_or_else(|e| e.into_inner()) = voices;
    *LIBRARY_PATH.lock().unwrap_or_else(|e| e.into_inner()) = Some(path);
}

fn save(voices: &[Voice]) -> Result<()> {
    if let Some(path) = LIBRARY_PATH.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(voices)?)?;
        std::fs::rename(&tmp, &path)?;
    }
    Ok(())
}

pub fn list() -> Vec<(String, u32)> {
    LIBRARY.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|v| (v.name.clone(), v.samples)).collect()
}

pub fn remove(name: &str) -> Result<bool> {
    let mut voices = LIBRARY.lock().unwrap_or_else(|e| e.into_inner());
    let before = voices.len();
    voices.retain(|v| v.name != name);
    let removed = voices.len() != before;
    if removed {
        save(&voices)?;
    }
    Ok(removed)
}

/// Add a voiceprint under `name`, averaging with an existing one of the same name.
pub fn learn(name: &str, embedding: &[f32]) -> Result<()> {
    let mut sample = embedding.to_vec();
    normalize(&mut sample);
    let mut voices = LIBRARY.lock().unwrap_or_else(|e| e.into_inner());
    match voices.iter_mut().find(|v| v.name.eq_ignore_ascii_case(name)) {
        Some(voice) => {
            let n = voice.samples as f32;
            for (v, s) in voice.embedding.iter_mut().zip(&sample) {
                *v = (*v * n + s) / (n + 1.0);
            }
            normalize(&mut voice.embedding);
            voice.samples += 1;
            voice.name = name.to_string();
        }
        None => voices.push(Voice { name: name.to_string(), embedding: sample, samples: 1 }),
    }
    save(&voices)
}

/// Best saved name for a speaker centroid, if it is similar enough and not in `taken`.
pub fn identify(centroid: &[f32], taken: &[String]) -> Option<String> {
    let voices = LIBRARY.lock().unwrap_or_else(|e| e.into_inner());
    voices
        .iter()
        .filter(|v| !taken.contains(&v.name) && v.embedding.len() == centroid.len())
        .map(|v| (cosine(centroid, &v.embedding), &v.name))
        .filter(|(score, _)| *score >= MATCH_THRESHOLD)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, name)| name.clone())
}

pub fn session_file(meeting_folder: &Path) -> PathBuf {
    meeting_folder.join("speakers.json")
}

pub fn save_session(meeting_folder: &Path, speakers: &[SessionSpeaker]) -> Result<()> {
    if speakers.is_empty() {
        return Ok(());
    }
    std::fs::write(session_file(meeting_folder), serde_json::to_vec(speakers)?)?;
    Ok(())
}

pub fn load_session(meeting_folder: &Path) -> Vec<SessionSpeaker> {
    std::fs::read_to_string(session_file(meeting_folder)).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learn_identify_and_remove() {
        let dir = std::env::temp_dir().join(format!("voices-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        init(&dir);
        let priya = vec![1.0, 0.1, 0.0];
        let marco = vec![0.0, 1.0, 0.2];
        learn("Priya", &priya).unwrap();
        learn("Marco", &marco).unwrap();
        assert_eq!(identify(&[0.9, 0.2, 0.05], &[]).as_deref(), Some("Priya"));
        // Already used by another speaker in this meeting: not assigned twice.
        assert_eq!(identify(&[0.9, 0.2, 0.05], &["Priya".to_string()]), None);
        // Unknown voice stays unnamed.
        assert_eq!(identify(&[0.0, 0.0, 1.0], &[]), None);
        learn("priya", &[0.8, 0.3, 0.0]).unwrap();
        assert!(list().iter().any(|(n, s)| n == "priya" && *s == 2));
        // Persisted.
        init(&dir);
        assert_eq!(list().len(), 2);
        assert!(remove("Marco").unwrap());
        assert_eq!(list().len(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }
}
