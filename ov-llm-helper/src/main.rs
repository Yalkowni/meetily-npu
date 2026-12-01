//! ov-llm-helper: Meetily's built-in summary helper for the Intel NPU.
//!
//! Speaks the same JSON-lines protocol as `llama-helper` (generate / ping / shutdown on stdin,
//! one JSON response per line on stdout), so the summary engine treats both alike. Instead of
//! llama.cpp it drives OpenVINO GenAI's `LLMPipeline` through its C API, loaded at runtime from
//! the folder this executable lives in. That folder carries its own OpenVINO 2026 runtime,
//! separate from the OpenVINO 2025 copy the speech engine uses next to Meetily's main exe.
//!
//! The model is an OpenVINO IR folder (INT4, symmetric, group size 128, the layout the NPU
//! compiler accepts) whose tokenizer has no chat template: Meetily formats prompts itself.
//! The pipeline tries NPU, then GPU, then CPU.

use std::ffi::{c_char, c_void, CStr, CString};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use libloading::Library;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Request {
    Generate {
        prompt: String,
        max_tokens: Option<i32>,
        context_size: Option<u32>,
        model_path: Option<String>,
        // Sampling fields of the llama-helper protocol are accepted and ignored: greedy decoding
        // gave the most faithful summaries on the NPU.
        #[allow(dead_code)]
        temperature: Option<f32>,
    },
    Ping,
    Shutdown,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Response {
    Response { text: String, error: Option<String> },
    Pong,
    Goodbye,
    Error { message: String },
}

// ---------------------------------------------------------------------------------------------
// OpenVINO GenAI C API (openvino/genai/c/llm_pipeline.h, generation_config.h)
// ---------------------------------------------------------------------------------------------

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

struct GenAi {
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
}

#[cfg(windows)]
fn load_library(path: &Path) -> Result<Library> {
    // LOAD_WITH_ALTERED_SEARCH_PATH: resolve this DLL's dependencies (openvino.dll, tbb12.dll, ...)
    // from its own folder rather than from the folder of the calling executable.
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
    unsafe {
        libloading::os::windows::Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH)
            .map(Library::from)
            .with_context(|| format!("loading {}", path.display()))
    }
}

#[cfg(not(windows))]
fn load_library(path: &Path) -> Result<Library> {
    unsafe { Library::new(path).with_context(|| format!("loading {}", path.display())) }
}

impl GenAi {
    fn load(dir: &Path) -> Result<Self> {
        let lib = load_library(&dir.join(if cfg!(windows) { "openvino_genai_c.dll" } else { "libopenvino_genai_c.so" }))?;
        let ov_c = load_library(&dir.join(if cfg!(windows) { "openvino_c.dll" } else { "libopenvino_c.so" })).ok();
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
}

struct Pipeline {
    handle: *mut Opaque,
    model: PathBuf,
    device: &'static str,
    max_prompt: u32,
}

/// Prompt length the NPU pipeline is compiled for. Meetily chunks transcripts to the model's
/// `context_size` (6144) minus 300 tokens, leaving ~2,300 tokens for the instructions.
/// NPU response budget (KV cache reserved for the answer).
const DEFAULT_MAX_PROMPT: u32 = 8192;
const MIN_RESPONSE: u32 = 1024;

fn create_pipeline(api: &GenAi, model: &Path, max_prompt: u32) -> Result<Pipeline> {
    let model_c = CString::new(model.to_string_lossy().as_bytes())?;
    let cache = model.join("npu-cache");
    let cache_c = CString::new(cache.to_string_lossy().as_bytes())?;
    let max_prompt_c = CString::new(max_prompt.to_string())?;
    let min_response_c = CString::new(MIN_RESPONSE.to_string())?;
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
                (api.pipeline_create)(
                    model_c.as_ptr(), device_c.as_ptr(), 6, &mut handle,
                    c"MAX_PROMPT_LEN".as_ptr(), max_prompt_c.as_ptr(),
                    c"MIN_RESPONSE_LEN".as_ptr(), min_response_c.as_ptr(),
                    c"CACHE_DIR".as_ptr(), cache_c.as_ptr(),
                )
            } else {
                (api.pipeline_create)(model_c.as_ptr(), device_c.as_ptr(), 2, &mut handle, c"CACHE_DIR".as_ptr(), cache_c.as_ptr())
            }
        };
        match api.check(status, &format!("creating the {} pipeline", device)) {
            Ok(()) if !handle.is_null() => {
                eprintln!("ov-llm-helper: {} pipeline ready in {:.1} s", device, started.elapsed().as_secs_f64());
                return Ok(Pipeline { handle, model: model.to_path_buf(), device, max_prompt });
            }
            Ok(()) => errors.push(format!("{}: no pipeline returned", device)),
            Err(error) => {
                eprintln!("ov-llm-helper: {}", error);
                errors.push(error.to_string());
            }
        }
    }
    bail!("no device could run the summary model: {}", errors.join("; "))
}

fn generate(api: &GenAi, pipeline: &Pipeline, prompt: &str, max_tokens: usize) -> Result<String> {
    let prompt_c = CString::new(prompt.replace('\0', ""))?;
    unsafe {
        let mut config: *mut Opaque = std::ptr::null_mut();
        api.check((api.config_create)(&mut config), "creating the generation config")?;
        let configured = api
            .check((api.config_set_max_new_tokens)(config, max_tokens), "setting max_new_tokens")
            .and_then(|_| api.check((api.config_set_do_sample)(config, false), "setting greedy decoding"));
        if let Err(error) = configured {
            (api.config_free)(config);
            return Err(error);
        }
        let mut results: *mut Opaque = std::ptr::null_mut();
        let status = (api.pipeline_generate)(pipeline.handle, prompt_c.as_ptr(), config, std::ptr::null(), &mut results);
        (api.config_free)(config);
        api.check(status, "generating")?;

        let mut size = 0usize;
        let status = (api.results_get_string)(results, std::ptr::null_mut(), &mut size);
        if status != OK || size == 0 {
            (api.results_free)(results);
            return api.check(status, "reading the result").map(|_| String::new());
        }
        let mut buffer = vec![0u8; size];
        let status = (api.results_get_string)(results, buffer.as_mut_ptr() as *mut c_char, &mut size);
        (api.results_free)(results);
        api.check(status, "reading the result")?;
        let text = CStr::from_bytes_until_nul(&buffer).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        // Qwen3 may still emit an (empty) reasoning block; keep only the answer.
        let text = match text.split_once("</think>") {
            Some((_, answer)) => answer.to_string(),
            None => text,
        };
        Ok(strip_outer_fence(&text))
    }
}

/// Meetily downloads the model as one uncompressed tar (so its regular single-file downloader
/// works); unpack it once into a folder next to it. A marker records which archive was unpacked.
fn model_dir(path: &Path) -> Result<PathBuf> {
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let archive_len = std::fs::metadata(path).with_context(|| format!("model {} missing", path.display()))?.len();
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("model");
    let stem = name.strip_suffix(".ovnpu.tar").or_else(|| name.strip_suffix(".tar")).unwrap_or(name);
    let dir = path.with_file_name(stem);
    let marker = dir.join(".unpacked-from");
    let expected = format!("{}", archive_len);
    if std::fs::read_to_string(&marker).ok().as_deref() == Some(expected.as_str()) {
        return Ok(dir);
    }
    eprintln!("ov-llm-helper: unpacking {} ...", path.display());
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let file = std::fs::File::open(path)?;
    let mut archive = tar::Archive::new(io::BufReader::new(file));
    // Give files the current time: the archive stores 1970 timestamps, and the NPU plugin's
    // weightless cache then took a ~40x slower path (308 s instead of 8 s per summary).
    archive.set_preserve_mtime(false);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let name = entry.path()?.into_owned();
        // Flat archive of model files only: refuse anything that could escape the folder.
        let file_name = name.file_name().ok_or_else(|| anyhow!("bad archive entry {:?}", name))?;
        if name.components().count() != 1 {
            bail!("unexpected archive entry {:?}", name);
        }
        entry.unpack(dir.join(file_name))?;
    }
    if !dir.join("openvino_model.xml").exists() {
        bail!("archive {} does not contain an OpenVINO model", path.display());
    }
    std::fs::write(&marker, expected)?;
    Ok(dir)
}

/// Remove a ```markdown ... ``` fence wrapped around the whole answer (small models like to add
/// one; Meetily would render it as a code block).
fn strip_outer_fence(text: &str) -> String {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(body) = rest.strip_suffix("```") {
            let body = body.split_once('\n').map_or("", |(lang, body)| if lang.trim().chars().all(|c| c.is_ascii_alphanumeric()) { body } else { rest });
            return body.trim().to_string();
        }
    }
    trimmed.to_string()
}

fn send(response: &Response) -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string(response)?)?;
    out.flush()?;
    Ok(())
}

fn runtime_dir() -> Result<PathBuf> {
    if let Ok(dir) = std::env::var("MEETILY_OV_GENAI_DIR") {
        return Ok(PathBuf::from(dir));
    }
    let exe = std::env::current_exe()?;
    Ok(exe.parent().ok_or_else(|| anyhow!("no exe folder"))?.to_path_buf())
}

fn main() -> Result<()> {
    eprintln!("ov-llm-helper starting");
    let api = match runtime_dir().and_then(|dir| GenAi::load(&dir)) {
        Ok(api) => Some(api),
        Err(error) => {
            eprintln!("ov-llm-helper: OpenVINO GenAI unavailable: {:#}", error);
            None
        }
    };
    let mut pipeline: Option<Pipeline> = None;

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match serde_json::from_str::<Request>(line) {
            Ok(Request::Ping) => send(&Response::Pong)?,
            Ok(Request::Shutdown) => {
                send(&Response::Goodbye)?;
                break;
            }
            Ok(Request::Generate { prompt, max_tokens, context_size, model_path, .. }) => {
                let Some(api) = api.as_ref() else {
                    send(&Response::Response { text: String::new(), error: Some("OpenVINO GenAI runtime is missing".into()) })?;
                    continue;
                };
                // NPU graphs are compiled for fixed sizes. 8192 prompt + 1024 response tokens is the
                // configuration measured at ~8 s per summary on a Core Ultra 9 386H; 7168 + 1536 ran
                // 40x slower (308 s), so the size is pinned rather than derived from the request.
                let _ = context_size;
                let max_prompt = DEFAULT_MAX_PROMPT;
                if let Some(path) = model_path.map(PathBuf::from) {
                    let path = match model_dir(&path) {
                        Ok(dir) => dir,
                        Err(error) => {
                            send(&Response::Response { text: String::new(), error: Some(format!("Failed to load model: {:#}", error)) })?;
                            continue;
                        }
                    };
                    let reload = pipeline.as_ref().map_or(true, |p| p.model != path || p.max_prompt != max_prompt);
                    if reload {
                        if let Some(old) = pipeline.take() {
                            unsafe { (api.pipeline_free)(old.handle) };
                        }
                        match create_pipeline(api, &path, max_prompt) {
                            Ok(p) => pipeline = Some(p),
                            Err(error) => {
                                send(&Response::Response { text: String::new(), error: Some(format!("Failed to load model: {:#}", error)) })?;
                                continue;
                            }
                        }
                    }
                }
                let Some(p) = pipeline.as_ref() else {
                    send(&Response::Response { text: String::new(), error: Some("No model loaded".into()) })?;
                    continue;
                };
                let started = Instant::now();
                // The NPU reserves MIN_RESPONSE tokens of KV cache for the answer; never ask for more.
                let max_tokens = max_tokens.unwrap_or(1024).clamp(1, MIN_RESPONSE as i32) as usize;
                match generate(api, p, &prompt, max_tokens) {
                    Ok(text) => {
                        eprintln!("ov-llm-helper: {} generated {} chars in {:.1} s", p.device, text.len(), started.elapsed().as_secs_f64());
                        send(&Response::Response { text, error: None })?;
                    }
                    Err(error) => send(&Response::Response { text: String::new(), error: Some(format!("Generation failed: {:#}", error)) })?,
                }
            }
            Err(error) => send(&Response::Error { message: format!("Invalid request: {}", error) })?,
        }
    }
    if let (Some(api), Some(p)) = (api.as_ref(), pipeline.take()) {
        unsafe { (api.pipeline_free)(p.handle) };
    }
    eprintln!("ov-llm-helper exiting");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_helper_requests() {
        let r: Request = serde_json::from_str(r#"{"type":"generate","prompt":"hi","max_tokens":10,"temperature":0.7,"top_k":20}"#).unwrap();
        assert!(matches!(r, Request::Generate { max_tokens: Some(10), .. }));
        assert!(matches!(serde_json::from_str::<Request>(r#"{"type":"ping"}"#).unwrap(), Request::Ping));
        assert_eq!(serde_json::to_string(&Response::Pong).unwrap(), r#"{"type":"pong"}"#);
    }

    #[test]
    fn strips_a_fence_around_the_whole_answer() {
        assert_eq!(strip_outer_fence("```markdown\n# Summary\n- a\n```"), "# Summary\n- a");
        assert_eq!(strip_outer_fence("```\n# Summary\n```"), "# Summary");
        assert_eq!(strip_outer_fence("# Summary\n```js\nx\n```"), "# Summary\n```js\nx\n```");
        assert_eq!(strip_outer_fence("  plain  "), "plain");
    }
}
