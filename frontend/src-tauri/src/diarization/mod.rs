//! Speaker identification ("diarization") for transcripts: each transcribed speech segment
//! gets a voiceprint from a small speaker-embedding model, and an online clusterer turns those
//! into "Speaker 1", "Speaker 2", ... labels that stay consistent within a recording.
//!
//! Off by default; enabling it downloads the 25 MB model once. With the `openvino` feature the
//! embedding model runs on the Intel NPU (4.5 ms per segment), otherwise on one CPU thread.

pub mod clusterer;
pub mod commands;
pub mod embedder;
pub mod fbank;
pub mod voices;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{anyhow, Result};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use clusterer::{SpeakerClusterer, DEFAULT_THRESHOLD};
use embedder::SpeakerEmbedder;

/// WeSpeaker ResNet34-LM trained on VoxCeleb (CC BY 4.0), ONNX export from sherpa-onnx.
const MODEL_FILE: &str = "wespeaker_en_voxceleb_resnet34_LM.onnx";
const MODEL_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx";
const MODEL_BYTES: u64 = 26_530_550;
const MODEL_SHA256: &str = "e9848563da86f263117134dfd7ad63c92355b37de492b55e325400c9d9c39012";

struct Diarizer {
    embedder: SpeakerEmbedder,
    clusterer: SpeakerClusterer,
    /// Name from the voice library for each speaker in this recording, once recognized.
    names: Vec<Option<String>>,
    /// Segments assigned to each speaker (identification is retried as the centroid settles).
    counts: Vec<u32>,
}

impl Diarizer {
    fn new(embedder: SpeakerEmbedder) -> Self {
        Self { embedder, clusterer: SpeakerClusterer::new(DEFAULT_THRESHOLD), names: Vec::new(), counts: Vec::new() }
    }

    fn reset(&mut self) {
        self.clusterer = SpeakerClusterer::new(DEFAULT_THRESHOLD);
        self.names.clear();
        self.counts.clear();
    }

    fn label(&self, speaker: usize) -> String {
        self.names.get(speaker).cloned().flatten().unwrap_or_else(|| format!("Speaker {}", speaker + 1))
    }

    /// Assign a segment to a speaker and return the label to show.
    fn assign(&mut self, embedding: &[f32]) -> String {
        let speaker = self.clusterer.assign(embedding);
        if self.names.len() <= speaker {
            self.names.resize(speaker + 1, None);
            self.counts.resize(speaker + 1, 0);
        }
        self.counts[speaker] += 1;
        // Try the voice library when a speaker first appears and as their centroid settles.
        let count = self.counts[speaker];
        if self.names[speaker].is_none() && (count <= 3 || count % 5 == 0) {
            let taken: Vec<String> = self.names.iter().flatten().cloned().collect();
            if let Some(name) = voices::identify(self.clusterer.centroid(speaker), &taken) {
                log::info!("Speaker {} recognized as a saved voice", speaker + 1);
                self.names[speaker] = Some(name);
            }
        }
        self.label(speaker)
    }

    fn session(&self) -> Vec<voices::SessionSpeaker> {
        (0..self.clusterer.speaker_count())
            .map(|i| {
                let mut embedding = self.clusterer.centroid(i).to_vec();
                voices::normalize(&mut embedding);
                voices::SessionSpeaker { label: self.label(i), embedding }
            })
            .collect()
    }
}

/// Speakers of the current recording with their voiceprints (saved with the meeting so a later
/// rename can teach the voice library).
pub fn session_speakers() -> Vec<voices::SessionSpeaker> {
    DIARIZER.lock().unwrap().as_ref().map(Diarizer::session).unwrap_or_default()
}

static DIARIZER: Mutex<Option<Diarizer>> = Mutex::new(None);

pub fn model_path(models_dir: &Path) -> PathBuf {
    models_dir.join("diarization").join(MODEL_FILE)
}

pub fn is_model_downloaded(models_dir: &Path) -> bool {
    std::fs::metadata(model_path(models_dir)).map_or(false, |m| m.len() == MODEL_BYTES)
}

/// Download the speaker model if it is missing, verifying its exact size and SHA-256.
pub async fn ensure_model(models_dir: &Path, progress: impl Fn(u64, u64)) -> Result<PathBuf> {
    let path = model_path(models_dir);
    if is_model_downloaded(models_dir) {
        return Ok(path);
    }
    let dir = path.parent().ok_or_else(|| anyhow!("invalid model path"))?;
    tokio::fs::create_dir_all(dir).await?;
    let partial = path.with_extension("onnx.part");

    let mut response = reqwest::get(MODEL_URL).await?.error_for_status()?;
    let mut file = tokio::fs::File::create(&partial).await?;
    let mut hasher = Sha256::new();
    let mut downloaded = 0u64;
    while let Some(chunk) = response.chunk().await? {
        downloaded += chunk.len() as u64;
        if downloaded > MODEL_BYTES {
            break;
        }
        hasher.update(&chunk);
        file.write_all(&chunk).await?;
        progress(downloaded, MODEL_BYTES);
    }
    file.flush().await?;
    drop(file);

    let digest = format!("{:x}", hasher.finalize());
    if downloaded != MODEL_BYTES || digest != MODEL_SHA256 {
        let _ = tokio::fs::remove_file(&partial).await;
        return Err(anyhow!(
            "speaker model download failed verification ({} bytes, sha256 {})",
            downloaded,
            digest
        ));
    }
    tokio::fs::rename(&partial, &path).await?;
    Ok(path)
}

/// Load the speaker model (blocking; call from a blocking context).
pub fn load(model_path: &Path, prefer_accelerator: bool) -> Result<()> {
    let embedder = SpeakerEmbedder::new(model_path, prefer_accelerator)?;
    *DIARIZER.lock().unwrap() = Some(Diarizer::new(embedder));
    Ok(())
}

pub fn unload() {
    *DIARIZER.lock().unwrap() = None;
}

pub fn is_loaded() -> bool {
    DIARIZER.lock().unwrap().is_some()
}

pub fn active_device() -> Option<crate::parakeet_engine::EncoderDevice> {
    DIARIZER.lock().unwrap().as_ref().map(|d| d.embedder.device())
}

/// Start numbering speakers from scratch (call when a recording or import starts).
pub fn reset_speakers() {
    if let Some(diarizer) = DIARIZER.lock().unwrap().as_mut() {
        diarizer.reset();
    }
}

/// `label_segment` on a blocking thread, for async callers. Free when diarization is off.
pub async fn label_segment_async(samples: &[f32]) -> Option<String> {
    if !is_loaded() {
        return None;
    }
    let samples = samples.to_vec();
    tokio::task::spawn_blocking(move || label_segment(&samples))
        .await
        .ok()
        .flatten()
}

/// Manual accuracy check over labeled meetings (not run by default). Each sub-directory of
/// `DIAR_MEETINGS_DIR` is one meeting of `seg_###_spk<id>.wav` files in speaking order:
///
/// ```text
/// $env:DIAR_MEETINGS_DIR="..."; $env:DIAR_MODEL="...\wespeaker_en_voxceleb_resnet34_LM.onnx"
/// $env:DIAR_DEVICE="npu"   # or "cpu"
/// cargo test --release --features openvino diarization_accuracy -- --ignored --nocapture
/// ```
#[cfg(test)]
mod accuracy {
    use std::collections::HashMap;
    use std::time::Instant;

    #[test]
    #[ignore = "needs labeled meetings, the speaker model and the staged ONNX Runtime"]
    fn diarization_accuracy() {
        let meetings = std::env::var("DIAR_MEETINGS_DIR").expect("set DIAR_MEETINGS_DIR");
        let model = std::env::var("DIAR_MODEL").expect("set DIAR_MODEL");
        let prefer_npu = std::env::var("DIAR_DEVICE").as_deref() != Ok("cpu");
        let runtime = concat!(env!("CARGO_MANIFEST_DIR"), "\\binaries\\onnxruntime\\onnxruntime.dll");
        ort::init_from(runtime).with_telemetry(false).commit().expect("load ONNX Runtime");
        super::load(std::path::Path::new(&model), prefer_npu).expect("load speaker model");
        println!("RESULT device={:?}", super::active_device());

        let mut dirs: Vec<_> = std::fs::read_dir(&meetings).unwrap().flatten().map(|e| e.path()).collect();
        dirs.sort();
        let mut elapsed = 0.0;
        let mut labeled = 0usize;
        for dir in dirs {
            super::reset_speakers();
            let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
            files.sort();
            let mut pairs = Vec::new();
            for file in files {
                let name = file.file_stem().unwrap().to_string_lossy().into_owned();
                let truth = name.rsplit("_spk").next().unwrap().to_string();
                let samples = crate::audio::decoder::decode_audio_file(&file).unwrap().to_whisper_format();
                let started = Instant::now();
                let label = super::label_segment(&samples);
                elapsed += started.elapsed().as_secs_f64();
                labeled += 1;
                pairs.push((truth, label.unwrap_or_else(|| "none".into())));
            }
            // Greedy one-to-one mapping of predicted to true speakers by co-occurrence.
            let mut counts: HashMap<(String, String), usize> = HashMap::new();
            for (t, p) in &pairs {
                *counts.entry((t.clone(), p.clone())).or_default() += 1;
            }
            let mut cells: Vec<_> = counts.into_iter().collect();
            cells.sort_by(|a, b| b.1.cmp(&a.1));
            let (mut used_t, mut used_p, mut correct) = (Vec::new(), Vec::new(), 0);
            for ((t, p), n) in cells {
                if !used_t.contains(&t) && !used_p.contains(&p) {
                    correct += n;
                    used_t.push(t);
                    used_p.push(p);
                }
            }
            let mut predicted: Vec<_> = pairs.iter().map(|(_, p)| p.clone()).collect();
            predicted.sort();
            predicted.dedup();
            println!(
                "RESULT {}: accuracy {:.1}% speakers found {}",
                dir.file_name().unwrap().to_string_lossy(),
                100.0 * correct as f64 / pairs.len() as f64,
                predicted.len()
            );
        }
        println!("RESULT {:.1} ms per segment (features + embedding + clustering)", 1000.0 * elapsed / labeled as f64);
    }
}

/// Speaker label for one speech segment (16 kHz mono), or `None` when diarization is off, the
/// segment is too short for a reliable voiceprint, or the model failed (logged, never fatal).
pub fn label_segment(samples: &[f32]) -> Option<String> {
    let mut guard = DIARIZER.lock().unwrap();
    let diarizer = guard.as_mut()?;
    match diarizer.embedder.embed(samples) {
        Ok(Some(embedding)) => {
            Some(diarizer.assign(&embedding))
        }
        Ok(None) => None,
        Err(error) => {
            log::warn!("Speaker embedding failed for a segment: {}", error);
            None
        }
    }
}
