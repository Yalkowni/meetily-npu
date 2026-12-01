// Types for Parakeet (NVIDIA NeMo) integration
export interface ParakeetModelInfo {
  name: string;
  path: string;
  size_mb: number;
  accuracy: ModelAccuracy;
  speed: ProcessingSpeed;
  status: ModelStatus;
  description?: string;
  quantization: QuantizationType;
}

export type QuantizationType = 'FP32' | 'Int8';
export type ModelAccuracy = 'High' | 'Good' | 'Decent';
export type ProcessingSpeed = 'Slow' | 'Medium' | 'Fast' | 'Very Fast' | 'Ultra Fast';

export type ModelStatus =
  | 'Available'
  | 'Missing'
  | { Downloading: { progress: number } }
  | { Error: string }
  | { Corrupted: { file_size: number; expected_min_size: number } };

export type CancelDownloadOutcome = 'cancelled' | 'pending';

// Where the Parakeet encoder runs (Intel NPU/GPU need a Windows build with the `openvino` feature,
// the Snapdragon NPU an ARM64 Windows build with the `qnn` feature)
export type ParakeetDevicePreference = 'auto' | 'npu' | 'cpu';
export type ParakeetEncoderDevice = 'cpu' | 'npu' | 'gpu';
// 'amd' (Ryzen AI) is experimental and untested on AMD hardware.
export type ParakeetAcceleratorVendor = 'intel' | 'snapdragon' | 'amd';

export interface ParakeetDeviceStatus {
  accelerator_supported: boolean;
  // null in builds without an accelerator
  accelerator_vendor: ParakeetAcceleratorVendor | null;
  preference: ParakeetDevicePreference;
  active_device: ParakeetEncoderDevice | null;
  fallback_reason: string | null;
}
export type ParakeetDownloadEventStatus = 'downloading' | 'completed' | 'cancelled';

export interface ParakeetDownloadProgressEvent {
  modelName: string;
  progress: number;
  downloaded_bytes?: number;
  total_bytes?: number;
  downloaded_mb?: number;
  total_mb?: number;
  speed_mbps?: number;
  status: ParakeetDownloadEventStatus;
}

export interface ParakeetEngineState {
  currentModel: string | null;
  availableModels: ParakeetModelInfo[];
  isLoading: boolean;
  error: string | null;
}

// User-friendly model display configuration
export interface ModelDisplayInfo {
  friendlyName: string;
  icon: string;
  tagline: string;
  recommended?: boolean;
  tier: 'fastest' | 'balanced' | 'precise';
}

export const MODEL_DISPLAY_CONFIG: Record<string, ModelDisplayInfo> = {
  'parakeet-tdt-0.6b-v3-int8': {
    friendlyName: 'Lightning',
    icon: '⚡',
    tagline: 'Real time • Best for speed, great accuracy',
    recommended: true,
    tier: 'fastest'
  },
  'parakeet-tdt-0.6b-v2-int8': {
    friendlyName: 'Compact',
    icon: '📦',
    tagline: 'Real time • Smaller size',
    tier: 'balanced'
  },
  'parakeet-tdt-0.6b-v3-fp32': {
    friendlyName: 'Precise',
    icon: '🎯',
    tagline: '20x real-time • Higher accuracy',
    tier: 'precise'
  },
  'parakeet-tdt-0.6b-v3-npu': {
    friendlyName: 'Intel NPU',
    icon: '🧠',
    tagline: 'Runs on the Intel AI Boost NPU • frees up your CPU',
    tier: 'fastest'
  }
};

// Model configuration for Parakeet models (matching Rust implementation)
// Supported models: parakeet-tdt-0.6b in v2 and v3 variants
// Source: https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx
export const PARAKEET_MODEL_CONFIGS: Record<string, Partial<ParakeetModelInfo>> = {
  'parakeet-tdt-0.6b-v3-int8': {
    description: 'Real time on M4 Max, optimized for speed',
    size_mb: 670, // Actual download: 652MB encoder + 18.2MB decoder + 0.2MB extras
    accuracy: 'High',
    speed: 'Ultra Fast',
    quantization: 'Int8'
  },
  'parakeet-tdt-0.6b-v2-int8': {
    description: '25x real-time, smaller size with good accuracy',
    size_mb: 661, // Actual download: 652MB encoder + 9MB decoder + 0.15MB extras
    accuracy: 'High',
    speed: 'Very Fast',
    quantization: 'Int8'
  },
  'parakeet-tdt-0.6b-v3-npu': {
    description: 'Runs on the Intel NPU (Windows builds with OpenVINO), CPU fallback elsewhere',
    size_mb: 2496, // FP32 encoder (41.8MB + 2.44GB weights) + int8 decoder 18.2MB + extras
    accuracy: 'High',
    speed: 'Ultra Fast',
    quantization: 'FP32'
  },
  'parakeet-tdt-0.6b-v3-fp32': {
    description: '20x real-time on M4 Max, higher precision',
    size_mb: 2554, // Actual download: 2.44GB + 41.8MB encoder + 72.5MB decoder + 0.2MB extras
    accuracy: 'High',
    speed: 'Fast',
    quantization: 'FP32'
  }
};

// Helper functions
export function getModelIcon(accuracy: ModelAccuracy): string {
  switch (accuracy) {
    case 'High': return '🔥';
    case 'Good': return '⚡';
    case 'Decent': return '🚀';
    default: return '📊';
  }
}

// Snapdragon (QNN) builds offer the same NPU model; only its wording differs.
const SNAPDRAGON_DISPLAY_OVERRIDES: Record<string, Partial<ModelDisplayInfo>> = {
  'parakeet-tdt-0.6b-v3-npu': {
    friendlyName: 'Snapdragon NPU',
    tagline: 'Runs on the Snapdragon Hexagon NPU • frees up your CPU'
  }
};

// AMD Ryzen AI (experimental, untested on AMD hardware): same NPU model, AMD wording.
const AMD_DISPLAY_OVERRIDES: Record<string, Partial<ModelDisplayInfo>> = {
  'parakeet-tdt-0.6b-v3-npu': {
    friendlyName: 'AMD NPU (experimental)',
    tagline: 'Experimental: runs on the AMD Ryzen AI NPU • needs AMD Ryzen AI Software'
  }
};

// Set from the backend's device status; Intel wording is the default.
let acceleratorVendor: ParakeetAcceleratorVendor = 'intel';

export function setAcceleratorVendor(vendor: ParakeetAcceleratorVendor | null | undefined): void {
  acceleratorVendor = vendor ?? 'intel';
}

// Get user-friendly display name for a model
export function getModelDisplayName(modelName: string): string {
  const displayInfo = getModelDisplayInfo(modelName);
  return displayInfo?.friendlyName || modelName;
}

// Get model display info (icon, tagline, etc.)
export function getModelDisplayInfo(modelName: string): ModelDisplayInfo | null {
  const info = MODEL_DISPLAY_CONFIG[modelName];
  if (!info) return null;
  const override =
    acceleratorVendor === 'snapdragon' ? SNAPDRAGON_DISPLAY_OVERRIDES[modelName]
    : acceleratorVendor === 'amd' ? AMD_DISPLAY_OVERRIDES[modelName]
    : undefined;
  return override ? { ...info, ...override } : info;
}

export function getStatusColor(status: ModelStatus): string {
  if (status === 'Available') return 'green';
  if (status === 'Missing') return 'gray';
  if (typeof status === 'object' && 'Downloading' in status) return 'blue';
  if (typeof status === 'object' && 'Error' in status) return 'red';
  return 'gray';
}

export function formatFileSize(sizeMb: number): string {
  if (sizeMb >= 1000) {
    return `${(sizeMb / 1000).toFixed(1)}GB`;
  }
  return `${sizeMb}MB`;
}

// Helper function to check if model is quantized
export function isQuantizedModel(modelName: string): boolean {
  return modelName.includes('int8');
}

// Helper function to get model performance badge
export function getModelPerformanceBadge(quantization: QuantizationType): { label: string; color: string } {
  switch (quantization) {
    case 'FP32':
      return { label: 'Full Precision', color: 'blue' };
    case 'Int8':
      return { label: 'Int8 Quantized', color: 'green' };
    default:
      return { label: 'Standard', color: 'gray' };
  }
}

export function getRecommendedModel(systemSpecs?: { ram: number; cores: number }): string {
  // Default to Int8 quantized model (fastest)
  if (!systemSpecs) return 'parakeet-tdt-0.6b-v3-int8';

  // For any system, prefer Int8 for speed
  // FP32 can be used if user explicitly wants higher precision
  return 'parakeet-tdt-0.6b-v3-int8';
}

// Tauri command wrappers for Parakeet backend
import { invoke } from '@tauri-apps/api/core';

export class ParakeetAPI {
  static async init(): Promise<void> {
    await invoke('parakeet_init');
  }

  static async getAvailableModels(): Promise<ParakeetModelInfo[]> {
    return await invoke('parakeet_get_available_models');
  }

  static async loadModel(modelName: string): Promise<void> {
    await invoke('parakeet_load_model', { modelName });
  }

  static async getCurrentModel(): Promise<string | null> {
    return await invoke('parakeet_get_current_model');
  }

  static async isModelLoaded(): Promise<boolean> {
    return await invoke('parakeet_is_model_loaded');
  }

  static async transcribeAudio(audioData: number[]): Promise<string> {
    return await invoke('parakeet_transcribe_audio', { audioData });
  }

  static async getModelsDirectory(): Promise<string> {
    return await invoke('parakeet_get_models_directory');
  }

  static async downloadModel(modelName: string): Promise<void> {
    await invoke('parakeet_download_model', { modelName });
  }

  static async cancelDownload(modelName: string): Promise<CancelDownloadOutcome> {
    return await invoke('parakeet_cancel_download', { modelName });
  }

  static async deleteCorruptedModel(modelName: string): Promise<string> {
    return await invoke('parakeet_delete_corrupted_model', { modelName });
  }

  static async hasAvailableModels(): Promise<boolean> {
    return await invoke('parakeet_has_available_models');
  }

  static async validateModelReady(): Promise<string> {
    return await invoke('parakeet_validate_model_ready');
  }

  static async openModelsFolder(): Promise<void> {
    await invoke('open_parakeet_models_folder');
  }

  static async getDeviceStatus(): Promise<ParakeetDeviceStatus> {
    return await invoke('parakeet_get_device_status');
  }

  static async setDevicePreference(preference: ParakeetDevicePreference): Promise<ParakeetDeviceStatus> {
    return await invoke('parakeet_set_device_preference', { preference });
  }
}
