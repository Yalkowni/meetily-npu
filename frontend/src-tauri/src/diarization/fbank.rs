//! Kaldi-compatible log-mel filterbank features, as expected by WeSpeaker speaker-embedding
//! models: 25 ms Povey windows every 10 ms, pre-emphasis 0.97, DC removal, 512-point FFT power
//! spectrum, 80 mel bins from 20 Hz to Nyquist, natural log, `snip_edges` framing, no dither.

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

pub const NUM_BINS: usize = 80;
const SAMPLE_RATE: f32 = 16_000.0;
const FRAME_LENGTH: usize = 400;
const FRAME_SHIFT: usize = 160;
const FFT_SIZE: usize = 512;
const PREEMPHASIS: f32 = 0.97;
const LOW_FREQ: f32 = 20.0;

pub struct Fbank {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    /// Per mel bin: first FFT bin and its weights.
    mel_banks: Vec<(usize, Vec<f32>)>,
}

fn mel_scale(freq: f32) -> f32 {
    1127.0 * (1.0 + freq / 700.0).ln()
}

impl Fbank {
    pub fn new() -> Self {
        let window = (0..FRAME_LENGTH)
            .map(|i| {
                let hann = 0.5
                    - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (FRAME_LENGTH - 1) as f32).cos();
                hann.powf(0.85)
            })
            .collect();

        let fft_bin_width = SAMPLE_RATE / FFT_SIZE as f32;
        let mel_low = mel_scale(LOW_FREQ);
        let mel_high = mel_scale(SAMPLE_RATE / 2.0);
        let mel_delta = (mel_high - mel_low) / (NUM_BINS + 1) as f32;
        let mel_banks = (0..NUM_BINS)
            .map(|bin| {
                let left = mel_low + bin as f32 * mel_delta;
                let center = left + mel_delta;
                let right = center + mel_delta;
                let mut first = None;
                let mut weights = Vec::new();
                for i in 0..FFT_SIZE / 2 {
                    let mel = mel_scale(fft_bin_width * i as f32);
                    if mel > left && mel < right {
                        let weight = if mel <= center {
                            (mel - left) / (center - left)
                        } else {
                            (right - mel) / (right - center)
                        };
                        first.get_or_insert(i);
                        weights.push(weight);
                    }
                }
                (first.unwrap_or(0), weights)
            })
            .collect();

        Self {
            fft: RealFftPlanner::<f32>::new().plan_fft_forward(FFT_SIZE),
            window,
            mel_banks,
        }
    }

    /// Features for 16 kHz mono audio in [-1, 1], one row of `NUM_BINS` per frame, with the
    /// per-utterance mean subtracted from every bin (WeSpeaker's CMN).
    pub fn compute(&self, samples: &[f32]) -> Vec<[f32; NUM_BINS]> {
        if samples.len() < FRAME_LENGTH {
            return Vec::new();
        }
        let num_frames = 1 + (samples.len() - FRAME_LENGTH) / FRAME_SHIFT;
        let mut frame = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut features = Vec::with_capacity(num_frames);

        for f in 0..num_frames {
            let start = f * FRAME_SHIFT;
            frame[FRAME_LENGTH..].iter_mut().for_each(|x| *x = 0.0);
            // Kaldi scales float audio to the int16 range before computing features.
            for (dst, src) in frame[..FRAME_LENGTH]
                .iter_mut()
                .zip(&samples[start..start + FRAME_LENGTH])
            {
                *dst = src * 32768.0;
            }
            let mean = frame[..FRAME_LENGTH].iter().sum::<f32>() / FRAME_LENGTH as f32;
            frame[..FRAME_LENGTH].iter_mut().for_each(|x| *x -= mean);
            for i in (1..FRAME_LENGTH).rev() {
                frame[i] -= PREEMPHASIS * frame[i - 1];
            }
            frame[0] -= PREEMPHASIS * frame[0];
            for (x, w) in frame[..FRAME_LENGTH].iter_mut().zip(&self.window) {
                *x *= w;
            }

            self.fft
                .process(&mut frame, &mut spectrum)
                .expect("FFT buffers have the planned sizes");
            let mut row = [0.0f32; NUM_BINS];
            for (out, (first, weights)) in row.iter_mut().zip(&self.mel_banks) {
                let energy: f32 = weights
                    .iter()
                    .zip(&spectrum[*first..])
                    .map(|(w, c)| w * c.norm_sqr())
                    .sum();
                *out = energy.max(f32::EPSILON).ln();
            }
            features.push(row);
        }

        let mut means = [0.0f32; NUM_BINS];
        for row in &features {
            for (m, v) in means.iter_mut().zip(row) {
                *m += v;
            }
        }
        means.iter_mut().for_each(|m| *m /= features.len() as f32);
        for row in &mut features {
            for (v, m) in row.iter_mut().zip(&means) {
                *v -= m;
            }
        }
        features
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic test signal shared with the Python reference used to produce the
    /// expected values (kaldi-native-fbank 1.x with the same options).
    fn test_signal() -> Vec<f32> {
        let mut state: u32 = 12345;
        (0..16_000)
            .map(|i| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let noise = ((state >> 16) & 0x7fff) as f32 / 32768.0 - 0.5;
                let t = i as f32 / 16_000.0;
                0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.2 * (2.0 * std::f32::consts::PI * 1375.0 * t).sin()
                    + 0.05 * noise
            })
            .collect()
    }

    #[test]
    fn matches_kaldi_reference() {
        let features = Fbank::new().compute(&test_signal());
        assert_eq!(features.len(), 98);
        // (frame, bin, expected) from kaldi-native-fbank on the same signal, after CMN.
        for (frame, bin, expected) in EXPECTED {
            let got = features[*frame][*bin];
            assert!(
                (got - expected).abs() < 2e-3,
                "frame {frame} bin {bin}: got {got}, expected {expected}"
            );
        }
    }

    const EXPECTED: &[(usize, usize, f32)] = &[
        (0, 0, 1.29690),
        (0, 5, 0.01716),
        (0, 20, -0.23106),
        (10, 40, 0.41947),
        (50, 10, -0.07108),
        (50, 79, 0.04457),
        (97, 33, -0.00082),
        (97, 60, -0.70123),
    ];
}
