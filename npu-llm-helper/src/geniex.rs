//! Snapdragon backend: Qualcomm GenieX (BSD-3-Clause) with its `qairt` plugin, which runs
//! Qualcomm AI Hub's precompiled LLM bundles on the Hexagon NPU through the QAIRT runtime the
//! GenieX SDK ships (QnnHtp + the v73 and v81 stubs/skels, so one runtime covers Snapdragon X
//! Elite/X Plus and X2).
//!
//! Layout next to this executable, mirroring the SDK's `lib/` folder:
//!   geniex.dll
//!   qairt\geniex_plugin.dll, geniex_core.dll, geniex-proc.dll, ...
//!   qairt\htp-files\QnnHtp.dll, QnnSystem.dll, QnnHtpV73Stub.dll, libQnnHtpV73Skel.so, ...
//!
//! The model is Qualcomm's per-chip bundle folder (QAIRT .bin shards + geniex.json); prompts
//! arrive already formatted by Meetily and are passed through unchanged.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use libloading::Library;

use crate::{load_library, Backend};

/// Longest answer generated per request.
pub const MAX_RESPONSE: u32 = 1024;

const GENIEX_POWER_MODE_BURST: i32 = 7;
const SAMPLER_FIELD_TEMPERATURE: u32 = 1 << 0;

#[repr(C)]
struct ProfileData {
    ttft: i64,
    media_time: i64,
    prompt_time: i64,
    decode_time: i64,
    prompt_tokens: i64,
    total_prompt_tokens: i64,
    generated_tokens: i64,
    prefill_speed: f64,
    decoding_speed: f64,
    draft_n_total: i64,
    draft_n_accepted: i64,
    stop_reason: *const c_char,
}

#[repr(C)]
struct ChatTemplateGrammar {
    grammar_type: i32,
    grammar: *mut c_char,
    lazy: bool,
    generation_prompt: *mut c_char,
    triggers: *mut c_void,
    trigger_count: i32,
    preserved_tokens: *mut i32,
    preserved_token_count: i32,
}

#[repr(C)]
struct SamplerConfig {
    temperature: f32,
    top_p: f32,
    top_k: i32,
    min_p: f32,
    repetition_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    seed: i32,
    grammar_path: *const c_char,
    grammar_string: *const c_char,
    ignore_eos: bool,
    chat_template_grammar: ChatTemplateGrammar,
    set_fields: u32,
}

#[repr(C)]
struct GenerationConfig {
    max_tokens: i32,
    stop: *const *const c_char,
    stop_count: i32,
    sampler_config: *mut SamplerConfig,
    image_paths: *const *const c_char,
    image_count: i32,
    audio_paths: *const *const c_char,
    audio_count: i32,
    sliding_window: bool,
    sliding_window_n_keep: i32,
}

#[repr(C)]
struct ModelConfig {
    n_ctx: i32,
    n_threads: i32,
    n_threads_batch: i32,
    n_batch: i32,
    n_ubatch: i32,
    n_seq_max: i32,
    n_gpu_layers: i32,
    chat_template_path: *const c_char,
    chat_template_content: *const c_char,
    spec_type: *const c_char,
    spec_draft_model: *const c_char,
    spec_n_max: i32,
    spec_n_min: i32,
    spec_p_min: f32,
    power_mode: i32,
}

#[repr(C)]
struct LlmCreateInput {
    model_path: *const c_char,
    tokenizer_path: *const c_char,
    config: ModelConfig,
    plugin_id: *const c_char,
    device_id: *const c_char,
}

type TokenCallback = unsafe extern "C" fn(*const c_char, *mut c_void) -> bool;

#[repr(C)]
struct LlmGenerateInput {
    prompt_utf8: *const c_char,
    config: *const GenerationConfig,
    on_token: Option<TokenCallback>,
    user_data: *mut c_void,
    input_ids: *const i32,
    input_ids_count: i32,
    input_embd: *const f32,
    input_embd_count: i32,
    input_embd_dim: i32,
}

#[repr(C)]
struct LlmGenerateOutput {
    full_text: *mut c_char,
    profile_data: ProfileData,
}

type Init = unsafe extern "C" fn() -> i32;
type SetPath = unsafe extern "C" fn(*const c_char) -> i32;
type SetLogLevel = unsafe extern "C" fn(i32) -> i32;
type ErrorMessage = unsafe extern "C" fn(i32) -> *const c_char;
type LlmCreate = unsafe extern "C" fn(*const LlmCreateInput, *mut *mut c_void) -> i32;
type LlmDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
type LlmReset = unsafe extern "C" fn(*mut c_void) -> i32;
type LlmGenerate = unsafe extern "C" fn(*mut c_void, *const LlmGenerateInput, *mut LlmGenerateOutput) -> i32;
type Free = unsafe extern "C" fn(*mut c_void);
type Version = unsafe extern "C" fn() -> *const c_char;

pub struct GenieX {
    _lib: Library,
    error_message: ErrorMessage,
    llm_create: LlmCreate,
    llm_destroy: LlmDestroy,
    llm_reset: LlmReset,
    llm_generate: LlmGenerate,
    free: Free,
    llm: *mut c_void,
}

impl GenieX {
    pub fn load(dir: &Path) -> Result<Self> {
        let lib = load_library(&dir.join("geniex.dll"))?;
        unsafe {
            let init: Init = *lib.get(b"geniex_init\0")?;
            let set_log_level: SetLogLevel = *lib.get(b"geniex_set_log_level\0")?;
            let set_runtime: SetPath = *lib.get(b"geniex_set_qairt_runtime_path\0")?;
            let version: Version = *lib.get(b"geniex_version\0")?;
            // Warnings and errors only: DEBUG/TRACE also raise QNN's log level and slow decoding.
            set_log_level(3);
            // The QAIRT runtime staged with the plugin (qairt\htp-files).
            let runtime = CString::new(dir.join("qairt").join("htp-files").to_string_lossy().as_bytes())?;
            set_runtime(runtime.as_ptr());
            let status = init();
            if status != 0 {
                bail!("geniex_init failed ({})", status);
            }
            let v = version();
            if !v.is_null() {
                eprintln!("npu-llm-helper: GenieX {}", CStr::from_ptr(v).to_string_lossy());
            }
            Ok(Self {
                error_message: *lib.get(b"geniex_get_error_message\0")?,
                llm_create: *lib.get(b"geniex_llm_create\0")?,
                llm_destroy: *lib.get(b"geniex_llm_destroy\0")?,
                llm_reset: *lib.get(b"geniex_llm_reset\0")?,
                llm_generate: *lib.get(b"geniex_llm_generate\0")?,
                free: *lib.get(b"geniex_free\0")?,
                _lib: lib,
                llm: std::ptr::null_mut(),
            })
        }
    }

    fn check(&self, status: i32, what: &str) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let message = unsafe {
            let text = (self.error_message)(status);
            if text.is_null() { String::new() } else { CStr::from_ptr(text).to_string_lossy().into_owned() }
        };
        Err(anyhow!("{} failed ({}): {}", what, status, message))
    }

    fn free_model(&mut self) {
        if !self.llm.is_null() {
            unsafe { (self.llm_destroy)(self.llm) };
            self.llm = std::ptr::null_mut();
        }
    }
}

impl Drop for GenieX {
    fn drop(&mut self) {
        self.free_model();
    }
}

impl Backend for GenieX {
    fn load_model(&mut self, model: &Path) -> Result<String> {
        self.free_model();
        let started = Instant::now();
        // The qairt plugin takes a file inside the bundle and reads genie_config.json from its folder.
        let model_c = CString::new(model.join("genie_config.json").to_string_lossy().as_bytes())?;
        let input = LlmCreateInput {
            model_path: model_c.as_ptr(),
            tokenizer_path: std::ptr::null(),
            config: ModelConfig {
                n_ctx: 0, // from the bundle
                n_threads: 0,
                n_threads_batch: 0,
                n_batch: 0,
                n_ubatch: 0,
                n_seq_max: 0,
                n_gpu_layers: 0,
                chat_template_path: std::ptr::null(),
                chat_template_content: std::ptr::null(),
                spec_type: std::ptr::null(),
                spec_draft_model: std::ptr::null(),
                spec_n_max: 0,
                spec_n_min: 0,
                spec_p_min: 0.0,
                power_mode: GENIEX_POWER_MODE_BURST,
            },
            plugin_id: c"qairt".as_ptr(),
            device_id: c"NPU".as_ptr(),
        };
        let mut llm: *mut c_void = std::ptr::null_mut();
        let status = unsafe { (self.llm_create)(&input, &mut llm) };
        self.check(status, "loading the model")?;
        if llm.is_null() {
            bail!("GenieX returned no model handle");
        }
        self.llm = llm;
        eprintln!("npu-llm-helper: QAIRT model ready in {:.1} s", started.elapsed().as_secs_f64());
        Ok("NPU".to_string())
    }

    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String> {
        if self.llm.is_null() {
            bail!("no model loaded");
        }
        // Each summary chunk is independent: start from an empty KV cache.
        let status = unsafe { (self.llm_reset)(self.llm) };
        self.check(status, "resetting the model")?;

        let prompt_c = CString::new(prompt.replace('\0', ""))?;
        let mut sampler = SamplerConfig {
            temperature: 0.0, // greedy
            top_p: 0.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
            grammar_path: std::ptr::null(),
            grammar_string: std::ptr::null(),
            ignore_eos: false,
            chat_template_grammar: ChatTemplateGrammar {
                grammar_type: 0,
                grammar: std::ptr::null_mut(),
                lazy: false,
                generation_prompt: std::ptr::null_mut(),
                triggers: std::ptr::null_mut(),
                trigger_count: 0,
                preserved_tokens: std::ptr::null_mut(),
                preserved_token_count: 0,
            },
            set_fields: SAMPLER_FIELD_TEMPERATURE,
        };
        let config = GenerationConfig {
            max_tokens: max_tokens.min(MAX_RESPONSE as usize) as i32,
            stop: std::ptr::null(),
            stop_count: 0,
            sampler_config: &mut sampler,
            image_paths: std::ptr::null(),
            image_count: 0,
            audio_paths: std::ptr::null(),
            audio_count: 0,
            sliding_window: false,
            sliding_window_n_keep: 0,
        };
        let input = LlmGenerateInput {
            prompt_utf8: prompt_c.as_ptr(),
            config: &config,
            on_token: None,
            user_data: std::ptr::null_mut(),
            input_ids: std::ptr::null(),
            input_ids_count: 0,
            input_embd: std::ptr::null(),
            input_embd_count: 0,
            input_embd_dim: 0,
        };
        // SAFETY: zeroed output struct of the exact C layout; the plugin fills it.
        let mut output: LlmGenerateOutput = unsafe { std::mem::zeroed() };
        let status = unsafe { (self.llm_generate)(self.llm, &input, &mut output) };
        self.check(status, "generating")?;
        let text = unsafe {
            if output.full_text.is_null() {
                String::new()
            } else {
                let text = CStr::from_ptr(output.full_text).to_string_lossy().into_owned();
                (self.free)(output.full_text as *mut c_void);
                text
            }
        };
        let p = &output.profile_data;
        eprintln!(
            "npu-llm-helper: prompt {} tokens at {:.0} tok/s, {} generated at {:.1} tok/s, stop {}",
            p.prompt_tokens,
            p.prefill_speed,
            p.generated_tokens,
            p.decoding_speed,
            if p.stop_reason.is_null() { "?".into() } else { unsafe { CStr::from_ptr(p.stop_reason) }.to_string_lossy() }
        );
        Ok(text)
    }
}
