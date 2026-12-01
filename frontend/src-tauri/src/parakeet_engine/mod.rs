//! Parakeet (NVIDIA NeMo) speech recognition engine module.
//!
//! This module provides a high-performance alternative to Whisper for speech-to-text transcription.
//! Parakeet offers significantly faster processing (up to Real time on modern hardware)
//! with comparable accuracy.
//!
//! # Features
//!
//! - **High Performance**: Real time on M4 Max, 20x on Zen 3, 5x on Skylake
//! - **Int8 Quantization**: Reduced memory footprint with minimal accuracy loss
//! - **ONNX Runtime**: Cross-platform support via ONNX
//! - **Unified API**: Compatible interface with Whisper engine
//!
//! # Module Structure
//!
//! - `parakeet_engine`: Main engine implementation
//! - `model`: ONNX model wrapper and inference logic
//! - `commands`: Tauri command interface for frontend integration
//! - `accel`: accelerated (NPU/GPU) encoder, shared by the backends below
//! - `openvino`: Intel NPU/GPU backend via the OpenVINO execution provider (x64 Windows, `openvino` feature)
//! - `qnn`: Qualcomm Hexagon NPU backend via the QNN execution provider (ARM64 Windows, `qnn` feature)
//!
//! `parakeet_openvino`, `parakeet_qnn` and `parakeet_accel` (either) are cfgs set by build.rs.

pub mod parakeet_engine;
pub mod model;
pub mod commands;
#[cfg(parakeet_accel)]
pub mod accel;
#[cfg(parakeet_openvino)]
pub mod openvino;
/// AMD Ryzen AI NPU (EXPERIMENTAL, untested on AMD hardware).
#[cfg(parakeet_openvino)]
pub mod vitis;
#[cfg(parakeet_openvino)]
pub mod x64;
#[cfg(parakeet_qnn)]
pub mod qnn;

pub use parakeet_engine::{ParakeetEngine, ParakeetEngineError, QuantizationType, ModelInfo, ModelStatus, DownloadProgress};
pub use model::{DevicePreference, EncoderDevice, ParakeetModel, ParakeetError, TimestampedResult};
pub use commands::*;
