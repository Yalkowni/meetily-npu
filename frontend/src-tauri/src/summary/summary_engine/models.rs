// Model definitions and prompt templates for built-in AI summary generation
// Designed for easy extension - just add new entries to get_available_models()

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

// ============================================================================
// Model Definitions
// ============================================================================

/// Sampling parameters supported by the built-in AI -> llama-helper pipeline.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SamplingParams {
    /// Temperature - 0.0 triggers greedy decoding in llama-helper.
    pub temperature: f32,

    /// Top-K sampling - limits vocabulary to top K tokens.
    pub top_k: i32,

    /// Top-P (nucleus) sampling - cumulative probability threshold.
    pub top_p: f32,

    /// Presence penalty - discourages reusing tokens that already appeared in the generated output.
    pub presence_penalty: f32,

    /// Frequency penalty - discourages repeated token frequency in the generated output.
    pub frequency_penalty: f32,

    /// Repeat penalty - llama.cpp repeat penalty, 1.0 disables it.
    pub repeat_penalty: f32,

    /// Number of recent generated tokens to apply penalties over, 0 disables penalties.
    pub penalty_last_n: i32,

    /// Stop tokens - generation stops when any of these appear in output
    pub stop_tokens: Vec<String>,
}

impl SamplingParams {
    /// Restrained near-greedy preset for fuller but still conservative output.
    pub fn tight_structured(stop_tokens: Vec<String>) -> Self {
        Self {
            temperature: 0.1,
            top_k: 20,
            top_p: 0.88,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            penalty_last_n: 0,
            stop_tokens,
        }
    }

    /// Summary-tuned Qwen 3.5 preset: non-greedy with mild repetition controls.
    pub fn qwen35_summary(stop_tokens: Vec<String>) -> Self {
        Self {
            temperature: 0.5,
            top_k: 20,
            top_p: 0.8,
            presence_penalty: 0.3,
            frequency_penalty: 0.0,
            repeat_penalty: 1.05,
            penalty_last_n: 256,
            stop_tokens,
        }
    }

    /// Gemma 3 instruct preset, matching the prior Gemma sampling behavior.
    pub fn gemma3_instruct(stop_tokens: Vec<String>) -> Self {
        Self {
            temperature: 1.0,
            top_k: 64,
            top_p: 0.95,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            penalty_last_n: 0,
            stop_tokens,
        }
    }

    /// Normalize built-in presets to the subset supported by llama-helper.
    pub fn sanitize_for_llama_helper(&self) -> Self {
        let temperature = if self.temperature.is_finite() {
            self.temperature.max(0.0)
        } else {
            0.0
        };
        let top_k = self.top_k.max(0);
        let top_p = if self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0 {
            self.top_p
        } else {
            1.0
        };
        let presence_penalty = if self.presence_penalty.is_finite() {
            self.presence_penalty.max(0.0)
        } else {
            0.0
        };
        let frequency_penalty = if self.frequency_penalty.is_finite() {
            self.frequency_penalty.max(0.0)
        } else {
            0.0
        };
        let repeat_penalty = if self.repeat_penalty.is_finite() && self.repeat_penalty > 0.0 {
            self.repeat_penalty
        } else {
            1.0
        };
        let penalty_last_n = self.penalty_last_n.max(0);

        Self {
            temperature,
            top_k,
            top_p,
            presence_penalty,
            frequency_penalty,
            repeat_penalty,
            penalty_last_n,
            stop_tokens: self.stop_tokens.clone(),
        }
    }
}

/// Definition of a built-in AI model with all metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDef {
    /// Model name in format "family:variant" (e.g., "gemma3:1b")
    /// This is what's stored in database as model field when provider="builtin-ai"
    pub name: String,

    /// Display name for UI (e.g., "Gemma 3 1B (Fast)")
    pub display_name: String,

    /// GGUF filename on disk (e.g., "gemma-3-1b-it-q4_0.gguf")
    pub gguf_file: String,

    /// Template name for prompt formatting (e.g., "gemma3")
    pub template: String,

    /// Download URL (HuggingFace or other source)
    pub download_url: String,

    /// File size in MiB. The field name is kept for API compatibility.
    pub size_mb: u64,

    /// Context window size in tokens (configurable per model!)
    /// This is used for chunking in processor.rs
    pub context_size: u32,

    /// Model layer count (for GPU offloading calculation)
    pub layer_count: u32,

    /// Sampling parameters for this model
    pub sampling: SamplingParams,

    /// Short description for UI
    pub description: String,
}

/// Get all available built-in AI models
/// Add new models here - the system will automatically detect and manage them
pub fn get_available_models() -> Vec<ModelDef> {
    #[allow(unused_mut)]
    let mut models = vec![
        // Qwen 3.5 2B - Balanced tier
        ModelDef {
            name: "qwen3.5:2b".to_string(),
            display_name: "Qwen 3.5 2B (Balanced)".to_string(),
            gguf_file: "Qwen3.5-2B-Q4_K_M.gguf".to_string(),
            template: "qwen3.5_nonthinking".to_string(),
            download_url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf".to_string(),
            size_mb: 1221,
            context_size: 32768,
            layer_count: 24,
            sampling: SamplingParams::qwen35_summary(vec!["<|im_end|>".to_string()]),
            description: "Balanced Qwen 3.5 model for built-in summaries. Higher quality with modest local requirements.".to_string(),
        },
        // Qwen 3.5 4B - High quality tier
        ModelDef {
            name: "qwen3.5:4b".to_string(),
            display_name: "Qwen 3.5 4B (High Quality)".to_string(),
            gguf_file: "Qwen3.5-4B-Q4_K_M.gguf".to_string(),
            template: "qwen3.5_nonthinking".to_string(),
            download_url: "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf".to_string(),
            size_mb: 2614,
            context_size: 32768,
            layer_count: 32,
            sampling: SamplingParams::qwen35_summary(vec!["<|im_end|>".to_string()]),
            description: "High-quality Qwen 3.5 model for built-in summaries. Best local Qwen option in the current lineup.".to_string(),
        },
        // Gemma 3 4B - Legacy alternative retained for users who prefer Gemma output.
        ModelDef {
            name: "gemma3:4b".to_string(),
            display_name: "Gemma 3 4B (Balanced)".to_string(),
            gguf_file: "gemma-3-4b-it-Q4_K_M.gguf".to_string(),
            template: "gemma3".to_string(),
            download_url: "https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/main/google_gemma-3-4b-it-Q4_K_M.gguf".to_string(),
            size_mb: 2374,
            context_size: 32768,
            layer_count: 35,
            sampling: SamplingParams::gemma3_instruct(vec!["<end_of_turn>".to_string()]),
            description: "Balanced model. Great quality/speed trade-off. Requires ~3.5GB RAM.".to_string(),
        },
        // Gemma 3 1B - Visible legacy tier retained for already-shipped users.
        ModelDef {
            name: "gemma3:1b".to_string(),
            display_name: "Gemma 3 1B (Fast)".to_string(),
            gguf_file: "gemma-3-1b-it-Q8_0.gguf".to_string(),
            template: "gemma3".to_string(),
            download_url: "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q8_0.gguf".to_string(),
            size_mb: 1019,
            context_size: 32768,
            layer_count: 26,
            sampling: SamplingParams::gemma3_instruct(vec!["<end_of_turn>".to_string()]),
            description: "Fastest model. Runs on any hardware with ~1GB RAM. Good for quick summaries.".to_string(),
        },
    ];
    // x64 serves Intel and AMD laptops: offer the NPU model for this machine's NPU.
    #[cfg(all(windows, feature = "openvino"))]
    if crate::npu_platform::npu_vendor() == crate::npu_platform::NpuVendor::Amd {
        models.push(amd_npu_summary_model());
    } else {
        models.push(npu_summary_model());
    }
    // Qualcomm compiles its NPU bundles per chip generation; offer the one for this machine.
    #[cfg(all(windows, feature = "qnn"))]
    if let Some(model) = qnn_summary_model() {
        models.push(model);
    }
    models
}

/// File suffix of Intel NPU models (an uncompressed tar of an OpenVINO IR folder).
pub const NPU_MODEL_SUFFIX: &str = ".ovnpu.tar";
/// File suffix of Snapdragon NPU models (Qualcomm AI Hub's GenieX/QAIRT bundle zip).
pub const QNN_MODEL_SUFFIX: &str = ".qnnnpu.zip";
/// File suffix of AMD Ryzen AI NPU models (an uncompressed tar of an ONNX Runtime GenAI folder).
pub const AMD_NPU_MODEL_SUFFIX: &str = ".rainpu.tar";

/// NPU models are run by `npu-llm-helper` instead of `llama-helper`.
pub fn is_npu_model_file(path: &std::path::Path) -> bool {
    let name = path.to_string_lossy();
    name.ends_with(NPU_MODEL_SUFFIX) || name.ends_with(QNN_MODEL_SUFFIX) || name.ends_with(AMD_NPU_MODEL_SUFFIX)
}

/// Qualcomm AI Hub's published Qwen3-1.7B bundles (Apache-2.0, w4a16, QAIRT 2.51, 4096-token
/// context), downloaded directly from Qualcomm. `MEETILY_QNN_SUMMARY_MODEL_URL` overrides it.
#[cfg(all(windows, feature = "qnn"))]
const QNN_BUNDLE_BASE: &str =
    "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/qwen3_1_7b/releases/v0.67.0";

/// Qwen3 1.7B on the Snapdragon NPU (the same model as the Intel NPU summarizer), run by GenieX's
/// QAIRT plugin. Qualcomm publishes one bundle per NPU generation: X Elite / X Plus (Hexagon v73)
/// and X2 (v81). Qualcomm measures ~23-39 tokens/s on X Elite and ~46-65 on X2 Elite.
/// `MEETILY_QNN_SUMMARY_SOC=x|x2` forces a bundle (testing).
#[cfg(all(windows, feature = "qnn"))]
fn qnn_summary_model() -> Option<ModelDef> {
    use crate::parakeet_engine::qnn::{soc_generation, SocGeneration};
    let generation = match std::env::var("MEETILY_QNN_SUMMARY_SOC").as_deref() {
        Ok("x") => Some(SocGeneration::X),
        Ok("x2") => Some(SocGeneration::X2),
        _ => soc_generation(),
    }?;
    let (chip, label, size_bytes) = match generation {
        SocGeneration::X => ("x_elite", "Snapdragon X Elite / X Plus", 1_537_998_426_u64),
        SocGeneration::X2 => ("x2_elite", "Snapdragon X2", 1_541_856_851_u64),
    };
    Some(ModelDef {
        name: "qwen3:1.7b-qnn".to_string(),
        display_name: "Qwen3 1.7B on Snapdragon NPU (Fast, low power)".to_string(),
        gguf_file: format!("qwen3-1.7b-{}{}", chip.replace('_', "-"), QNN_MODEL_SUFFIX),
        // Same ChatML layout with an empty reasoning block as the other Qwen3 models.
        template: "qwen3.5_nonthinking".to_string(),
        download_url: std::env::var("MEETILY_QNN_SUMMARY_MODEL_URL").unwrap_or_else(|_| {
            format!("{}/qwen3_1_7b-geniex_qairt-w4a16-qualcomm_snapdragon_{}.zip", QNN_BUNDLE_BASE, chip)
        }),
        size_mb: size_bytes / (1024 * 1024),
        // The bundle's KV cache holds 4096 tokens; leave room for instructions and the answer.
        context_size: 2560,
        layer_count: 28,
        sampling: SamplingParams::qwen35_summary(vec!["<|im_end|>".to_string()]),
        description: format!("Runs on the {} NPU: summarizes a meeting while the CPU stays idle.", label),
    })
}

/// Where the NPU model is published (the fork's GitHub release). `MEETILY_NPU_SUMMARY_MODEL_URL`
/// overrides it.
#[cfg(all(windows, feature = "openvino"))]
const NPU_SUMMARY_MODEL_URL: &str =
    "https://github.com/Yalkowni/meetily-npu/releases/download/models-v1/qwen3-1.7b-npu-int4.ovnpu.tar";

/// Qwen3 1.7B for the Intel NPU: INT4 symmetric, group size 128 (the channel-wise variant the
/// NPU also accepts loses too much accuracy on a 1.7B model and loops), tokenizer without a chat
/// template because Meetily formats prompts itself. Summarizes a 7-minute meeting in ~8 s using
/// ~2 CPU-seconds on a Core Ultra 9 386H; see docs/NPU_ACCELERATION.md.
#[cfg(all(windows, feature = "openvino"))]
fn npu_summary_model() -> ModelDef {
    ModelDef {
        name: "qwen3:1.7b-npu".to_string(),
        display_name: "Qwen3 1.7B on NPU (Fast, low power)".to_string(),
        gguf_file: format!("qwen3-1.7b-npu-int4{}", NPU_MODEL_SUFFIX),
        // Same ChatML layout with an empty reasoning block as Qwen 3.5 non-thinking.
        template: "qwen3.5_nonthinking".to_string(),
        download_url: std::env::var("MEETILY_NPU_SUMMARY_MODEL_URL").unwrap_or_else(|_| NPU_SUMMARY_MODEL_URL.to_string()),
        size_mb: 1012,
        // Transcript chunk size; the helper compiles the NPU graph for this plus instructions.
        context_size: 6144,
        layer_count: 28,
        sampling: SamplingParams::qwen35_summary(vec!["<|im_end|>".to_string()]),
        description: "Runs on the Intel NPU: summarizes a meeting in seconds while the CPU stays idle. Intel Core Ultra only.".to_string(),
    }
}

/// Where the AMD NPU model is published: Hugging Face, since the 2.66 GB file is over GitHub's
/// 2 GB release-file limit (repackaged unchanged from `amd/Qwen3-1.7B_rai_1.9.0_npu`).
/// `MEETILY_AMD_SUMMARY_MODEL_URL` overrides it.
#[cfg(all(windows, feature = "openvino"))]
const AMD_SUMMARY_MODEL_URL: &str =
    "https://huggingface.co/Yalkowni/meetily-npu-models/resolve/main/qwen3-1.7b-ryzenai-1.9.rainpu.tar";

/// Qwen3 1.7B for the AMD Ryzen AI NPU (XDNA 2): AMD's own build (AWQ UINT4 weights, BFP16
/// activations, NPU-only), run by ONNX Runtime GenAI from AMD Ryzen AI Software 1.9, which the
/// user installs from AMD.
///
/// EXPERIMENTAL AND UNTESTED ON AMD HARDWARE: written without access to a Ryzen AI laptop. The
/// helper's code path was run only with the CPU build of ONNX Runtime GenAI. The context size is
/// conservative: AMD's config prefills in chunks of up to 4096 tokens and lists 4096 as the
/// maximum prompt for recent releases.
#[cfg(all(windows, feature = "openvino"))]
fn amd_npu_summary_model() -> ModelDef {
    ModelDef {
        name: "qwen3:1.7b-ryzenai".to_string(),
        display_name: "Qwen3 1.7B on AMD NPU (Experimental)".to_string(),
        gguf_file: format!("qwen3-1.7b-ryzenai-1.9{}", AMD_NPU_MODEL_SUFFIX),
        template: "qwen3.5_nonthinking".to_string(),
        download_url: std::env::var("MEETILY_AMD_SUMMARY_MODEL_URL").unwrap_or_else(|_| AMD_SUMMARY_MODEL_URL.to_string()),
        size_mb: 2537,
        context_size: 3072,
        layer_count: 28,
        sampling: SamplingParams::qwen35_summary(vec!["<|im_end|>".to_string()]),
        description: "Experimental, untested on AMD hardware: runs on the AMD Ryzen AI NPU (Ryzen AI 300 / Max). Requires AMD Ryzen AI Software 1.9 from AMD.".to_string(),
    }
}

/// Get a specific model by name
pub fn get_model_by_name(name: &str) -> Option<ModelDef> {
    get_available_models().into_iter().find(|m| m.name == name)
}

/// Get the default model (first in list)
pub fn get_default_model() -> ModelDef {
    get_available_models()
        .into_iter()
        .next()
        .expect("At least one model must be defined")
}

/// Resolve model name to full file path in the models directory
pub fn get_model_path(app_data_dir: &PathBuf, model_name: &str) -> Result<PathBuf> {
    let model = get_model_by_name(model_name)
        .ok_or_else(|| anyhow!("Unknown model: {}", model_name))?;

    let models_dir = get_models_directory(app_data_dir);
    let model_path = models_dir.join(&model.gguf_file);

    Ok(model_path)
}

/// Get the models directory path for built-in AI
pub fn get_models_directory(app_data_dir: &PathBuf) -> PathBuf {
    app_data_dir.join("models").join("summary")
}

// ============================================================================
// Prompt Templates (Model-Specific Formatting)
// ============================================================================

/// Gemma 3 chat template format
pub const GEMMA3_TEMPLATE: &str = "\
<start_of_turn>user
{system_prompt}<end_of_turn>
<start_of_turn>user
{user_prompt}<end_of_turn>
<start_of_turn>model
";

/// Qwen 3.5 non-thinking chat template format.
/// This starts the assistant turn with an empty think block so generation begins
/// in direct-response mode for summaries.
pub const QWEN35_NONTHINKING_TEMPLATE: &str = "\
<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{user_prompt}<|im_end|>
<|im_start|>assistant
<think>

</think>

";

/// Plain ChatML (Qwen 2.5 and other ChatML instruct models without a reasoning mode).
pub const CHATML_TEMPLATE: &str = "\
<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{user_prompt}<|im_end|>
<|im_start|>assistant
";

fn escape_user_prompt_control_markers(user_prompt: &str) -> String {
    user_prompt
        .replace("<|im_start|>", "< |im_start| >")
        .replace("<|im_end|>", "< |im_end| >")
        .replace("<start_of_turn>", "< start_of_turn >")
        .replace("<end_of_turn>", "< end_of_turn >")
        .replace("<think>", "< think >")
        .replace("</think>", "< /think >")
}

/// Format a prompt using the specified template
///
/// # Arguments
/// * `template_name` - Template identifier (e.g., "gemma3", "chatml", "llama3")
/// * `system_prompt` - System message (instructions for the model)
/// * `user_prompt` - User message (actual task/question)
///
/// # Returns
/// Formatted prompt string ready to send to llama-helper
pub fn format_prompt(
    template_name: &str,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String> {
    let template = match template_name {
        "gemma3" => GEMMA3_TEMPLATE,
        "qwen3.5_nonthinking" => QWEN35_NONTHINKING_TEMPLATE,
        "chatml" => CHATML_TEMPLATE,
        _ => return Err(anyhow!("Unknown template: {}", template_name)),
    };

    let escaped_user_prompt = escape_user_prompt_control_markers(user_prompt);

    let formatted = template
        .replace("{system_prompt}", system_prompt)
        .replace("{user_prompt}", &escaped_user_prompt);

    Ok(formatted)
}

// ============================================================================
// Configuration Constants
// ============================================================================

/// Default max tokens for generation (increased for better summary quality)
pub const DEFAULT_MAX_TOKENS: i32 = 4096;

/// Idle timeout for sidecar (seconds) - can be overridden via LLAMA_IDLE_TIMEOUT env var
pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 300; // 5 minutes
/// NPU models reload in ~3 s but hold up to ~3 GB while loaded, so free them sooner.
pub const NPU_IDLE_TIMEOUT_SECS: u64 = 30;

/// How long a loaded model may sit idle before the helper is shut down.
pub fn idle_timeout_for(model_path: Option<&std::path::Path>, default_secs: u64) -> u64 {
    match model_path {
        Some(path) if is_npu_model_file(path) => default_secs.min(NPU_IDLE_TIMEOUT_SECS),
        _ => default_secs,
    }
}

/// Generation timeout (how long to wait for a response)
pub const GENERATION_TIMEOUT_SECS: u64 = 900; // 15 minutes

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npu_models_unload_after_30_seconds() {
        use std::path::Path;
        for npu in ["qwen3-1.7b-npu-int4.ovnpu.tar", "qwen3-1.7b-x-elite.qnnnpu.zip", "qwen3-1.7b-ryzenai-1.9.rainpu.tar"] {
            assert_eq!(idle_timeout_for(Some(Path::new(npu)), 300), 30, "{}", npu);
        }
        assert_eq!(idle_timeout_for(Some(Path::new("Qwen3.5-2B-Q4_K_M.gguf")), 300), 300);
        assert_eq!(idle_timeout_for(None, 300), 300);
        // A shorter user setting (LLAMA_IDLE_TIMEOUT) still wins.
        assert_eq!(idle_timeout_for(Some(Path::new("m.ovnpu.tar")), 10), 10);
    }

    #[test]
    fn qwen35_models_are_registered_with_expected_metadata() {
        let qwen_2b = get_model_by_name("qwen3.5:2b").expect("qwen 2b model should exist");
        assert_eq!(qwen_2b.display_name, "Qwen 3.5 2B (Balanced)");
        assert_eq!(qwen_2b.gguf_file, "Qwen3.5-2B-Q4_K_M.gguf");
        assert_eq!(qwen_2b.template, "qwen3.5_nonthinking");
        assert_eq!(
            qwen_2b.download_url,
            "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf"
        );
        assert_eq!(qwen_2b.size_mb, 1221);
        assert_eq!(qwen_2b.context_size, 32768);
        assert_eq!(qwen_2b.layer_count, 24);
        assert_eq!(qwen_2b.sampling, SamplingParams::qwen35_summary(vec!["<|im_end|>".to_string()]));

        let qwen_4b = get_model_by_name("qwen3.5:4b").expect("qwen 4b model should exist");
        assert_eq!(qwen_4b.display_name, "Qwen 3.5 4B (High Quality)");
        assert_eq!(qwen_4b.gguf_file, "Qwen3.5-4B-Q4_K_M.gguf");
        assert_eq!(qwen_4b.template, "qwen3.5_nonthinking");
        assert_eq!(
            qwen_4b.download_url,
            "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf"
        );
        assert_eq!(qwen_4b.size_mb, 2614);
        assert_eq!(qwen_4b.context_size, 32768);
        assert_eq!(qwen_4b.layer_count, 32);
        assert_eq!(qwen_4b.sampling, SamplingParams::qwen35_summary(vec!["<|im_end|>".to_string()]));
    }

    #[test]
    fn gemma_models_use_huggingface_urls_and_gemma3_instruct_sampling() {
        let gemma_1b = get_model_by_name("gemma3:1b").expect("gemma 1b model should exist");
        assert_eq!(gemma_1b.gguf_file, "gemma-3-1b-it-Q8_0.gguf");
        assert_eq!(
            gemma_1b.download_url,
            "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q8_0.gguf"
        );
        assert_eq!(gemma_1b.sampling, SamplingParams::gemma3_instruct(vec!["<end_of_turn>".to_string()]));
        assert_eq!(gemma_1b.sampling.temperature, 1.0);
        assert_eq!(gemma_1b.sampling.top_k, 64);
        assert_eq!(gemma_1b.sampling.top_p, 0.95);
        assert_eq!(gemma_1b.sampling.presence_penalty, 0.0);
        assert_eq!(gemma_1b.sampling.frequency_penalty, 0.0);
        assert_eq!(gemma_1b.sampling.repeat_penalty, 1.0);
        assert_eq!(gemma_1b.sampling.penalty_last_n, 0);

        let gemma_4b = get_model_by_name("gemma3:4b").expect("gemma 4b model should exist");
        assert_eq!(
            gemma_4b.download_url,
            "https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/main/google_gemma-3-4b-it-Q4_K_M.gguf"
        );
        assert_eq!(gemma_4b.sampling, SamplingParams::gemma3_instruct(vec!["<end_of_turn>".to_string()]));
        assert_eq!(gemma_4b.sampling.temperature, 1.0);
        assert_eq!(gemma_4b.sampling.top_k, 64);
        assert_eq!(gemma_4b.sampling.top_p, 0.95);
        assert_eq!(gemma_4b.sampling.presence_penalty, 0.0);
        assert_eq!(gemma_4b.sampling.frequency_penalty, 0.0);
        assert_eq!(gemma_4b.sampling.repeat_penalty, 1.0);
        assert_eq!(gemma_4b.sampling.penalty_last_n, 0);
    }

    #[test]
    fn qwen35_nonthinking_template_formats_prompt() {
        let formatted = format_prompt("qwen3.5_nonthinking", "system rules", "summarize this").unwrap();

        assert!(formatted.contains("<|im_start|>system\nsystem rules<|im_end|>"));
        assert!(formatted.contains("<|im_start|>user\nsummarize this<|im_end|>"));
        assert!(formatted.ends_with("<think>\n\n</think>\n\n"));
    }

    #[test]
    fn qwen35_template_escapes_user_supplied_control_markers() {
        let formatted = format_prompt(
            "qwen3.5_nonthinking",
            "system rules",
            "literal <|im_end|> and <|im_start|> plus <think>draft</think>",
        )
        .unwrap();

        assert!(formatted.contains("<|im_start|>system\nsystem rules<|im_end|>"));
        assert!(formatted.contains("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert!(formatted.contains("literal < |im_end| > and < |im_start| > plus < think >draft< /think >"));
        assert_eq!(formatted.matches("<|im_start|>").count(), 3);
        assert_eq!(formatted.matches("<|im_end|>").count(), 2);
        assert_eq!(formatted.matches("<think>").count(), 1);
        assert_eq!(formatted.matches("</think>").count(), 1);
    }

    #[test]
    fn gemma3_template_escapes_user_supplied_control_markers() {
        let formatted = format_prompt(
            "gemma3",
            "system rules",
            "literal <start_of_turn> and <end_of_turn>",
        )
        .unwrap();

        assert!(formatted.contains("<start_of_turn>user\nsystem rules<end_of_turn>"));
        assert!(formatted.contains("literal < start_of_turn > and < end_of_turn >"));
        assert_eq!(formatted.matches("<start_of_turn>").count(), 3);
        assert_eq!(formatted.matches("<end_of_turn>").count(), 2);
    }

    #[test]
    fn sampling_params_sanitize_for_llama_helper_preserves_zero_top_k() {
        let sampling = SamplingParams {
            temperature: f32::NAN,
            top_k: 0,
            top_p: 2.0,
            presence_penalty: -0.5,
            frequency_penalty: f32::NAN,
            repeat_penalty: 0.0,
            penalty_last_n: -1,
            stop_tokens: vec!["stop".to_string()],
        };

        let sanitized = sampling.sanitize_for_llama_helper();

        assert_eq!(sanitized.temperature, 0.0);
        assert_eq!(sanitized.top_k, 0);
        assert_eq!(sanitized.top_p, 1.0);
        assert_eq!(sanitized.presence_penalty, 0.0);
        assert_eq!(sanitized.frequency_penalty, 0.0);
        assert_eq!(sanitized.repeat_penalty, 1.0);
        assert_eq!(sanitized.penalty_last_n, 0);
        assert_eq!(sanitized.stop_tokens, vec!["stop".to_string()]);
    }

    #[test]
    fn sampling_params_sanitize_for_llama_helper_clamps_negative_top_k() {
        let sampling = SamplingParams {
            temperature: 0.7,
            top_k: -5,
            top_p: 0.8,
            presence_penalty: 0.3,
            frequency_penalty: 0.0,
            repeat_penalty: 1.05,
            penalty_last_n: 256,
            stop_tokens: vec!["stop".to_string()],
        };

        let sanitized = sampling.sanitize_for_llama_helper();

        assert_eq!(sanitized.top_k, 0);
        assert_eq!(sanitized.temperature, 0.7);
        assert_eq!(sanitized.top_p, 0.8);
        assert_eq!(sanitized.presence_penalty, 0.3);
        assert_eq!(sanitized.repeat_penalty, 1.05);
        assert_eq!(sanitized.penalty_last_n, 256);
    }

    #[test]
    fn sampling_params_sanitize_for_llama_helper_keeps_positive_top_k() {
        let sampling = SamplingParams::qwen35_summary(vec!["stop".to_string()]);

        let sanitized = sampling.sanitize_for_llama_helper();

        assert_eq!(sanitized.top_k, 20);
    }
}
