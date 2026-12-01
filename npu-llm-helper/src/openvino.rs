//! Intel backend: OpenVINO GenAI `LLMPipeline` through its C API (openvino_genai_c.dll),
//! loaded from this executable's folder, which carries its own OpenVINO 2026 runtime separate
//! from the OpenVINO 2025 copy the speech engine uses next to Meetily's main exe.
//!
//! The model is an OpenVINO IR folder (INT4 symmetric, group size 128: the layout the NPU
//! compiler accepts without losing too much accuracy) whose tokenizer has no chat template.
//! Devices are tried NPU, then GPU, then CPU.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use libloading::Library;

use crate::{load_library, Backend};

type Status = i32;
const OK: Status = 0;

#[repr(C)]
struct Opaque {
    _private: [u8; 0],
}

type PipelineCreate =
    unsafe extern "C" fn(*const c_char, *const c_char, usize, *mut *mut Opaque, ...) -> Status;
type PipelineFree = unsafe extern "C" fn(*mut Opaque);
type PipelineGenerate =
    unsafe extern "C" fn(*mut Opaque, *const c_char, *const Opaque, *const c_void, *mut *mut Opaque) -> Status;
type ConfigCreate = unsafe extern "C" fn(*mut *mut Opaque) -> Status;
type ConfigFree = unsafe extern "C" fn(*mut Opaque);
type ConfigSetSize = unsafe extern "C" fn(*mut Opaque, usize) -> Status;
type ConfigSetBool = unsafe extern "C" fn(*mut Opaque, bool) -> Status;
type ResultsGetString = unsafe extern "C" fn(*const Opaque, *mut c_char, *mut usize) -> Status;
type ResultsFree = unsafe extern "C" fn(*mut Opaque);
type GetLastErrMsg = unsafe extern "C" fn() -> *const c_char;

/// Prompt length the NPU graph is compiled for. Meetily chunks transcripts to the model's
/// `context_size` (6144) minus 300 tokens, leaving ~2,300 tokens for the instructions. The size
/// is pinned: 7168 + 1536 compiled to a graph that ran 40x slower.
const MAX_PROMPT: u32 = 8192;
/// NPU response budget (KV cache reserved for the answer).
pub const MAX_RESPONSE: u32 = 1024;

pub struct OpenVino {
    _lib: Library,
    /// openvino_c.dll, for error messages.
    ov_c: Option<Library>,
    pipeline_create: PipelineCreate,
    pipeline_free: PipelineFree,
    pipeline_generate: PipelineGenerate,
    config_create: ConfigCreate,
    config_free: ConfigFree,
    config_set_max_new_tokens: ConfigSetSize,
    config_set_do_sample: ConfigSetBool,
    results_get_string: ResultsGetString,
    results_free: ResultsFree,
    pipeline: *mut Opaque,
}

impl OpenVino {
    pub fn load(dir: &Path) -> Result<Self> {
        let lib = load_library(&dir.join("openvino_genai_c.dll"))?;
        let ov_c = load_library(&dir.join("openvino_c.dll")).ok();
        unsafe {
            Ok(Self {
                pipeline_create: *lib.get(b"ov_genai_llm_pipeline_create\0")?,
                pipeline_free: *lib.get(b"ov_genai_llm_pipeline_free\0")?,
                pipeline_generate: *lib.get(b"ov_genai_llm_pipeline_generate\0")?,
                config_create: *lib.get(b"ov_genai_generation_config_create\0")?,
                config_free: *lib.get(b"ov_genai_generation_config_free\0")?,
                config_set_max_new_tokens: *lib.get(b"ov_genai_generation_config_set_max_new_tokens\0")?,
                config_set_do_sample: *lib.get(b"ov_genai_generation_config_set_do_sample\0")?,
                results_get_string: *lib.get(b"ov_genai_decoded_results_get_string\0")?,
                results_free: *lib.get(b"ov_genai_decoded_results_free\0")?,
                ov_c,
                _lib: lib,
                pipeline: std::ptr::null_mut(),
            })
        }
    }

    fn last_error(&self) -> String {
        let Some(lib) = &self.ov_c else { return String::new() };
        unsafe {
            let Ok(get) = lib.get::<GetLastErrMsg>(b"ov_get_last_err_msg\0") else { return String::new() };
            let msg = get();
            if msg.is_null() {
                String::new()
            } else {
                CStr::from_ptr(msg).to_string_lossy().into_owned()
            }
        }
    }

    fn check(&self, status: Status, what: &str) -> Result<()> {
        if status == OK {
            Ok(())
        } else {
            let detail = self.last_error();
            Err(anyhow!("{} failed (status {}){}{}", what, status, if detail.is_empty() { "" } else { ": " }, detail.trim()))
        }
    }

    fn free_pipeline(&mut self) {
        if !self.pipeline.is_null() {
            unsafe { (self.pipeline_free)(self.pipeline) };
            self.pipeline = std::ptr::null_mut();
        }
    }
}

impl Drop for OpenVino {
    fn drop(&mut self) {
        self.free_pipeline();
    }
}

impl Backend for OpenVino {
    fn load_model(&mut self, model: &Path) -> Result<String> {
        self.free_pipeline();
        let model_c = CString::new(model.to_string_lossy().as_bytes())?;
        let cache_c = CString::new(model.join("npu-cache").to_string_lossy().as_bytes())?;
        let max_prompt_c = CString::new(MAX_PROMPT.to_string())?;
        let min_response_c = CString::new(MAX_RESPONSE.to_string())?;
        let mut errors = Vec::new();
        let forced = std::env::var("MEETILY_SUMMARY_DEVICE").ok();
        let devices: Vec<&'static str> = match forced.as_deref() {
            Some("CPU") => vec!["CPU"],
            Some("GPU") => vec!["GPU"],
            Some("NPU") => vec!["NPU"],
            _ => vec!["NPU", "GPU", "CPU"],
        };
        for device in devices {
            let device_c = CString::new(device)?;
            let mut handle: *mut Opaque = std::ptr::null_mut();
            let started = Instant::now();
            let status = unsafe {
                if device == "NPU" {
                    (self.pipeline_create)(
                        model_c.as_ptr(), device_c.as_ptr(), 6, &mut handle,
                        c"MAX_PROMPT_LEN".as_ptr(), max_prompt_c.as_ptr(),
                        c"MIN_RESPONSE_LEN".as_ptr(), min_response_c.as_ptr(),
                        c"CACHE_DIR".as_ptr(), cache_c.as_ptr(),
                    )
                } else {
                    (self.pipeline_create)(model_c.as_ptr(), device_c.as_ptr(), 2, &mut handle, c"CACHE_DIR".as_ptr(), cache_c.as_ptr())
                }
            };
            match self.check(status, &format!("creating the {} pipeline", device)) {
                Ok(()) if !handle.is_null() => {
                    eprintln!("npu-llm-helper: {} pipeline ready in {:.1} s", device, started.elapsed().as_secs_f64());
                    self.pipeline = handle;
                    return Ok(device.to_string());
                }
                Ok(()) => errors.push(format!("{}: no pipeline returned", device)),
                Err(error) => {
                    eprintln!("npu-llm-helper: {}", error);
                    errors.push(error.to_string());
                }
            }
        }
        bail!("no device could run the summary model: {}", errors.join("; "))
    }

    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String> {
        if self.pipeline.is_null() {
            bail!("no model loaded");
        }
        let prompt_c = CString::new(prompt.replace('\0', ""))?;
        unsafe {
            let mut config: *mut Opaque = std::ptr::null_mut();
            self.check((self.config_create)(&mut config), "creating the generation config")?;
            let configured = self
                .check((self.config_set_max_new_tokens)(config, max_tokens.min(MAX_RESPONSE as usize)), "setting max_new_tokens")
                .and_then(|_| self.check((self.config_set_do_sample)(config, false), "setting greedy decoding"));
            if let Err(error) = configured {
                (self.config_free)(config);
                return Err(error);
            }
            let mut results: *mut Opaque = std::ptr::null_mut();
            let status = (self.pipeline_generate)(self.pipeline, prompt_c.as_ptr(), config, std::ptr::null(), &mut results);
            (self.config_free)(config);
            self.check(status, "generating")?;

            let mut size = 0usize;
            let status = (self.results_get_string)(results, std::ptr::null_mut(), &mut size);
            if status != OK || size == 0 {
                (self.results_free)(results);
                return self.check(status, "reading the result").map(|_| String::new());
            }
            let mut buffer = vec![0u8; size];
            let status = (self.results_get_string)(results, buffer.as_mut_ptr() as *mut c_char, &mut size);
            (self.results_free)(results);
            self.check(status, "reading the result")?;
            Ok(CStr::from_bytes_until_nul(&buffer).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default())
        }
    }
}
