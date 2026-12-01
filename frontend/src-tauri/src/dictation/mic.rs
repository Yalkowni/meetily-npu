//! Microphone capture for dictation: mono f32 at the device rate, plus a live level meter.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};

/// Audio kept from just before the key went down when the microphone stays open, so the
/// first syllable is not clipped.
const PRE_ROLL_SECONDS: f32 = 0.3;

struct Shared {
    samples: Mutex<Vec<f32>>,
    recording: AtomicBool,
    /// Peak level of the most recent callback, as f32 bits.
    level: AtomicU32,
    failed: AtomicBool,
    pre_roll: usize,
}

/// An open input stream. Not `Send` (cpal streams are tied to their thread on some hosts):
/// create, use and drop it on the dictation worker thread.
pub struct Mic {
    _stream: Stream,
    shared: Arc<Shared>,
    pub sample_rate: u32,
}

fn find_device(name: Option<&str>) -> Result<cpal::Device> {
    let host = cpal::default_host();
    if let Some(name) = name {
        if let Ok(devices) = host.input_devices() {
            for device in devices {
                if device.name().map_or(false, |n| n == name) {
                    return Ok(device);
                }
            }
        }
        log::warn!("Dictation microphone '{}' not found; using the default microphone", name);
    }
    host.default_input_device().ok_or_else(|| anyhow!("No microphone found"))
}

impl Mic {
    pub fn open(device_name: Option<&str>) -> Result<Self> {
        let device = find_device(device_name)?;
        let config = device.default_input_config()?;
        let sample_rate = config.sample_rate().0;
        let channels = config.channels() as usize;
        let shared = Arc::new(Shared {
            samples: Mutex::new(Vec::with_capacity(sample_rate as usize * 10)),
            recording: AtomicBool::new(false),
            level: AtomicU32::new(0),
            failed: AtomicBool::new(false),
            pre_roll: (sample_rate as f32 * PRE_ROLL_SECONDS) as usize,
        });

        fn push(shared: &Shared, channels: usize, frames: impl Iterator<Item = f32>) {
            let mut mono = Vec::new();
            let mut sum = 0.0;
            let mut count = 0;
            for sample in frames {
                sum += sample;
                count += 1;
                if count == channels {
                    mono.push(sum / channels as f32);
                    sum = 0.0;
                    count = 0;
                }
            }
            let peak = mono.iter().fold(0.0f32, |peak, s| peak.max(s.abs()));
            shared.level.store(peak.to_bits(), Ordering::Relaxed);
            let mut samples = shared.samples.lock().unwrap_or_else(|e| e.into_inner());
            samples.extend_from_slice(&mono);
            if !shared.recording.load(Ordering::Relaxed) && samples.len() > shared.pre_roll * 2 {
                let excess = samples.len() - shared.pre_roll;
                samples.drain(..excess);
            }
        }

        let on_error = {
            let shared = shared.clone();
            move |error| {
                log::warn!("Dictation microphone stream error: {}", error);
                shared.failed.store(true, Ordering::SeqCst);
            }
        };
        let stream_config = config.config();
        let stream = match config.sample_format() {
            SampleFormat::F32 => {
                let shared = shared.clone();
                device.build_input_stream(
                    &stream_config,
                    move |data: &[f32], _| push(&shared, channels, data.iter().copied()),
                    on_error,
                    None,
                )?
            }
            SampleFormat::I16 => {
                let shared = shared.clone();
                device.build_input_stream(
                    &stream_config,
                    move |data: &[i16], _| {
                        push(&shared, channels, data.iter().map(|&s| s as f32 / 32768.0))
                    },
                    on_error,
                    None,
                )?
            }
            SampleFormat::I32 => {
                let shared = shared.clone();
                device.build_input_stream(
                    &stream_config,
                    move |data: &[i32], _| {
                        push(&shared, channels, data.iter().map(|&s| s as f32 / 2147483648.0))
                    },
                    on_error,
                    None,
                )?
            }
            SampleFormat::U16 => {
                let shared = shared.clone();
                device.build_input_stream(
                    &stream_config,
                    move |data: &[u16], _| {
                        push(&shared, channels, data.iter().map(|&s| (s as f32 - 32768.0) / 32768.0))
                    },
                    on_error,
                    None,
                )?
            }
            other => return Err(anyhow!("Unsupported microphone sample format {:?}", other)),
        };
        stream.play()?;
        Ok(Mic { _stream: stream, shared, sample_rate })
    }

    /// Start collecting audio (keeping the pre-roll already buffered).
    pub fn begin(&self) {
        self.shared.recording.store(true, Ordering::SeqCst);
    }

    /// Stop collecting and return everything recorded since `begin`.
    pub fn finish(&self) -> Vec<f32> {
        self.shared.recording.store(false, Ordering::SeqCst);
        std::mem::take(&mut *self.shared.samples.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Peak level (0..1) of the latest audio callback.
    pub fn level(&self) -> f32 {
        f32::from_bits(self.shared.level.load(Ordering::Relaxed))
    }

    /// True after the device reported an error (unplugged, default device changed, ...).
    pub fn failed(&self) -> bool {
        self.shared.failed.load(Ordering::SeqCst)
    }
}
