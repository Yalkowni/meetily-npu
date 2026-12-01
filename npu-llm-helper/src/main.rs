//! npu-llm-helper: Meetily's built-in summary helper for NPUs.
//!
//! Speaks the same JSON-lines protocol as `llama-helper` (generate / ping / shutdown on stdin,
//! one JSON response per line on stdout), so the summary engine treats both alike. The backend
//! depends on the processor the helper is built for:
//!
//! - x86_64, Intel Core Ultra: OpenVINO GenAI, see `openvino.rs`.
//! - x86_64, AMD Ryzen AI: ONNX Runtime GenAI with AMD's NPU runtime, see `oga.rs`
//!   (EXPERIMENTAL, NOT TESTED ON AMD HARDWARE).
//! - aarch64 (Snapdragon X): Qualcomm GenieX with its QAIRT plugin, see `geniex.rs`.
//!
//! On x86_64 the runtime is chosen by the model's format (an OpenVINO IR folder or an ONNX Runtime
//! GenAI folder); Meetily only offers the model that matches the laptop's NPU.
//!
//! Runtimes are loaded from the folder this executable lives in (`npu-llm\` in an install).
//! Models arrive as one archive (Meetily's downloader handles single files): a tar for Intel,
//! Qualcomm's own zip for Snapdragon. They are unpacked next to it on first use. Meetily formats
//! prompts itself; the helper passes them through unchanged.

#[cfg(not(target_arch = "aarch64"))]
mod oga;
#[cfg(not(target_arch = "aarch64"))]
mod openvino;
#[cfg(target_arch = "aarch64")]
mod geniex;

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
        #[allow(dead_code)]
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

/// One NPU LLM runtime.
pub trait Backend {
    /// Load the model folder; returns the device it runs on.
    fn load_model(&mut self, model: &Path) -> Result<String>;
    /// Complete an already formatted prompt (greedy).
    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String>;
}

#[cfg(not(target_arch = "aarch64"))]
const MAX_RESPONSE: u32 = if openvino::MAX_RESPONSE < oga::MAX_RESPONSE { openvino::MAX_RESPONSE } else { oga::MAX_RESPONSE };
#[cfg(target_arch = "aarch64")]
const MAX_RESPONSE: u32 = geniex::MAX_RESPONSE;

/// Archive suffixes Meetily uses for NPU models; the unpacked folder drops them.
const MODEL_SUFFIXES: &[&str] = &[".ovnpu.tar", ".qnnnpu.zip", ".qnnnpu.tar", ".rainpu.tar", ".rainpu.zip", ".tar", ".zip"];

/// Model formats, identified by a file in the unpacked folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    #[cfg(not(target_arch = "aarch64"))]
    OpenVino,
    #[cfg(not(target_arch = "aarch64"))]
    Oga,
    #[cfg(target_arch = "aarch64")]
    GenieX,
}

const MODEL_KINDS: &[(&str, ModelKind)] = &[
    #[cfg(not(target_arch = "aarch64"))]
    ("openvino_model.xml", ModelKind::OpenVino),
    #[cfg(not(target_arch = "aarch64"))]
    ("genai_config.json", ModelKind::Oga),
    #[cfg(target_arch = "aarch64")]
    ("genie_config.json", ModelKind::GenieX),
];

fn model_kind(dir: &Path) -> Option<ModelKind> {
    MODEL_KINDS.iter().find(|(marker, _)| dir.join(marker).exists()).map(|(_, kind)| *kind)
}

#[cfg(windows)]
pub fn load_library(path: &Path) -> Result<Library> {
    // LOAD_WITH_ALTERED_SEARCH_PATH: resolve this DLL's dependencies from its own folder rather
    // than from the folder of the calling executable.
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
    unsafe {
        libloading::os::windows::Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH)
            .map(Library::from)
            .with_context(|| format!("loading {}", path.display()))
    }
}

#[cfg(not(windows))]
pub fn load_library(path: &Path) -> Result<Library> {
    unsafe { Library::new(path).with_context(|| format!("loading {}", path.display())) }
}

fn load_backend(dir: &Path, kind: ModelKind) -> Result<Box<dyn Backend>> {
    Ok(match kind {
        #[cfg(not(target_arch = "aarch64"))]
        ModelKind::OpenVino => Box::new(openvino::OpenVino::load(dir)?),
        #[cfg(not(target_arch = "aarch64"))]
        ModelKind::Oga => Box::new(oga::Oga::load(dir)?),
        #[cfg(target_arch = "aarch64")]
        ModelKind::GenieX => Box::new(geniex::GenieX::load(dir)?),
    })
}

/// Unpack the downloaded model tar once into a folder next to it. A marker records which archive
/// was unpacked, so a re-downloaded model is unpacked again.
fn model_dir(path: &Path) -> Result<PathBuf> {
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let archive_len = std::fs::metadata(path).with_context(|| format!("model {} missing", path.display()))?.len();
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("model");
    let stem = MODEL_SUFFIXES.iter().find_map(|s| name.strip_suffix(s)).unwrap_or(name);
    if stem == name {
        bail!("{} is not a model archive", path.display());
    }
    let dir = path.with_file_name(stem);
    let marker = dir.join(".unpacked-from");
    let expected = format!("{}", archive_len);
    if std::fs::read_to_string(&marker).ok().as_deref() == Some(expected.as_str()) {
        return Ok(dir);
    }
    eprintln!("npu-llm-helper: unpacking {} ...", path.display());
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    if name.ends_with(".zip") {
        unpack_zip(path, &dir)?;
    } else {
        unpack_tar(path, &dir)?;
    }
    if model_kind(&dir).is_none() {
        bail!("archive {} does not contain a model for this processor", path.display());
    }
    std::fs::write(&marker, expected)?;
    Ok(dir)
}

/// Flat tar of model files (Intel models, packed by us).
fn unpack_tar(path: &Path, dir: &Path) -> Result<()> {
    let file = std::fs::File::open(path)?;
    let mut archive = tar::Archive::new(io::BufReader::new(file));
    // Give files the current time: the archive stores 1970 timestamps.
    archive.set_preserve_mtime(false);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let name = entry.path()?.into_owned();
        // Model files and subfolders (AMD's models have `cache/`) only: refuse links and any path
        // that could leave the folder (`unpack_in` also rejects `..` and absolute paths).
        let safe = name.components().all(|c| matches!(c, std::path::Component::Normal(_)));
        let kind = entry.header().entry_type();
        if !safe {
            bail!("unexpected archive entry {:?} (path)", name);
        }
        if !(kind.is_file() || kind.is_dir()) {
            bail!("unexpected archive entry {:?} (type {:?})", name, kind);
        }
        if !entry.unpack_in(dir).with_context(|| format!("unpacking {:?}", name))? {
            bail!("unexpected archive entry {:?} (outside the folder)", name);
        }
    }
    Ok(())
}

/// Qualcomm AI Hub bundle zip: model files inside one top-level folder, which is dropped.
fn unpack_zip(path: &Path, dir: &Path) -> Result<()> {
    let mut archive = zip::ZipArchive::new(io::BufReader::new(std::fs::File::open(path)?))?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index)?;
        if entry.is_dir() {
            continue;
        }
        // enclosed_name rejects absolute paths and `..`; keep only the file name.
        let name = entry.enclosed_name().ok_or_else(|| anyhow!("unsafe archive entry {:?}", entry.name()))?;
        if name.components().count() > 2 {
            bail!("unexpected archive entry {:?}", name);
        }
        let file_name = name.file_name().ok_or_else(|| anyhow!("bad archive entry {:?}", name))?.to_owned();
        let mut out = std::fs::File::create(dir.join(file_name))?;
        io::copy(&mut entry, &mut out)?;
    }
    Ok(())
}

/// Keep only the answer: drop an (empty) reasoning block and a ```markdown fence wrapped around
/// the whole text (small models like to add one; Meetily would render it as a code block).
fn clean_answer(text: &str) -> String {
    let text = match text.split_once("</think>") {
        Some((_, answer)) => answer,
        None => text,
    };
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
    if let Ok(dir) = std::env::var("MEETILY_NPU_LLM_DIR") {
        return Ok(PathBuf::from(dir));
    }
    let exe = std::env::current_exe()?;
    Ok(exe.parent().ok_or_else(|| anyhow!("no exe folder"))?.to_path_buf())
}

fn failure(message: String) -> Response {
    Response::Response { text: String::new(), error: Some(message) }
}

fn main() -> Result<()> {
    eprintln!("npu-llm-helper starting");
    // Runtimes load with the first model of their format, so a machine only loads its own.
    let mut backend: Option<(ModelKind, Box<dyn Backend>)> = None;
    let mut loaded: Option<(PathBuf, String)> = None;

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
            Ok(Request::Generate { prompt, max_tokens, model_path, .. }) => {
                if let Some(path) = model_path.map(PathBuf::from) {
                    let dir = match model_dir(&path) {
                        Ok(dir) => dir,
                        Err(error) => {
                            send(&failure(format!("Failed to load model: {:#}", error)))?;
                            continue;
                        }
                    };
                    if loaded.as_ref().map_or(true, |(current, _)| *current != dir) {
                        loaded = None;
                        let Some(kind) = model_kind(&dir) else {
                            send(&failure(format!("{} is not a model this helper can run", dir.display())))?;
                            continue;
                        };
                        if backend.as_ref().map_or(true, |(current, _)| *current != kind) {
                            backend = None;
                            match runtime_dir().and_then(|runtime| load_backend(&runtime, kind)) {
                                Ok(runtime) => backend = Some((kind, runtime)),
                                Err(error) => {
                                    eprintln!("npu-llm-helper: NPU LLM runtime unavailable: {:#}", error);
                                    send(&failure(format!("The NPU LLM runtime is missing from this installation: {:#}", error)))?;
                                    continue;
                                }
                            }
                        }
                        let (_, runtime) = backend.as_mut().expect("loaded above");
                        match runtime.load_model(&dir) {
                            Ok(device) => loaded = Some((dir, device)),
                            Err(error) => {
                                send(&failure(format!("Failed to load model: {:#}", error)))?;
                                continue;
                            }
                        }
                    }
                }
                let (Some((_, device)), Some((_, runtime))) = (loaded.as_ref(), backend.as_mut()) else {
                    send(&failure("No model loaded".into()))?;
                    continue;
                };
                let started = Instant::now();
                let max_tokens = max_tokens.unwrap_or(1024).clamp(1, MAX_RESPONSE as i32) as usize;
                match runtime.generate(&prompt, max_tokens) {
                    Ok(raw) => {
                        let text = clean_answer(&raw);
                        eprintln!("npu-llm-helper: {} generated {} chars in {:.1} s", device, text.len(), started.elapsed().as_secs_f64());
                        send(&Response::Response { text, error: None })?;
                    }
                    Err(error) => send(&failure(format!("Generation failed: {:#}", error)))?,
                }
            }
            Err(error) => send(&Response::Error { message: format!("Invalid request: {}", error) })?,
        }
    }
    eprintln!("npu-llm-helper exiting");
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
    fn cleans_fences_and_reasoning() {
        assert_eq!(clean_answer("```markdown\n# Summary\n- a\n```"), "# Summary\n- a");
        assert_eq!(clean_answer("```\n# Summary\n```"), "# Summary");
        assert_eq!(clean_answer("# Summary\n```js\nx\n```"), "# Summary\n```js\nx\n```");
        assert_eq!(clean_answer("<think>\n</think>\n\n  plain  "), "plain");
    }

    fn tar_with(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut builder = tar::Builder::new(Vec::new());
        for (name, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_entry_type(tar::EntryType::Regular);
            // set_path refuses "..", so write the raw name to test what a hostile archive holds.
            let bytes = name.as_bytes();
            header.as_old_mut().name[..bytes.len()].copy_from_slice(bytes);
            header.set_cksum();
            builder.append(&header, *data).unwrap();
        }
        builder.into_inner().unwrap()
    }

    #[test]
    fn unpacks_subfolders_and_refuses_escapes() {
        let root = std::env::temp_dir().join(format!("npu-llm-tar-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let good = root.join("good.tar");
        std::fs::write(&good, tar_with(&[("genai_config.json", b"{}"), ("cache/txn_bins.zip", b"x")])).unwrap();
        let out = root.join("good");
        std::fs::create_dir_all(&out).unwrap();
        unpack_tar(&good, &out).unwrap();
        assert!(out.join("cache").join("txn_bins.zip").exists());
        assert_eq!(model_kind(&out), Some(ModelKind::Oga));

        let bad = root.join("bad.tar");
        std::fs::write(&bad, tar_with(&[("../escaped.txt", b"x")])).unwrap();
        let out = root.join("bad");
        std::fs::create_dir_all(&out).unwrap();
        assert!(unpack_tar(&bad, &out).is_err());
        assert!(!root.join("escaped.txt").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unpacked_folder_drops_the_archive_suffix() {
        let dir = std::env::temp_dir().join(format!("npu-llm-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let not_archive = dir.join("model.gguf");
        std::fs::write(&not_archive, b"x").unwrap();
        assert!(model_dir(&not_archive).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
