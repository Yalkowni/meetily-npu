//! AMD backend: ONNX Runtime GenAI ("OGA") through its C API (onnxruntime-genai.dll), as used by
//! AMD Ryzen AI Software for LLMs on the XDNA 2 NPU (Ryzen AI 300, Ryzen AI Max and newer).
//!
//! **EXPERIMENTAL AND UNTESTED ON AMD HARDWARE.** This code was written without access to a Ryzen
//! AI laptop. It has been exercised only with the CPU build of ONNX Runtime GenAI on an Intel
//! machine (same C API, same model format), which checks the API usage, tokenization and the
//! generation loop, but not AMD's runtime, its NPU execution, speed or memory use.
//!
//! The runtime is AMD's build of onnxruntime-genai plus its ONNX Runtime and custom-op DLLs: the
//! `deployment\` folder of AMD Ryzen AI Software, which the user installs from AMD (its licence
//! does not allow bundling it in an MIT installer). It is found through `MEETILY_RYZENAI_DIR`,
//! then `npu-llm\ryzenai\` next to this helper, then `%RYZEN_AI_INSTALLATION_PATH%\deployment`
//! (set by AMD's installer), and loaded by absolute path so it never mixes with the ONNX Runtime
//! the speech engine uses (this helper is a separate process anyway). The model is
//! AMD's pre-quantized NPU build (`amd/Qwen3-1.7B_rai_1.9.0_npu`: AWQ UINT4 weights, BFP16
//! activations); its `genai_config.json` already selects AMD's execution provider, so the helper
//! does not override providers. `MEETILY_OGA_PROVIDER=cpu` forces the CPU (for tests).
//!
//! Only C API functions present in onnxruntime-genai 0.6 through 0.18 are used, since AMD's
//! releases pin different versions (Ryzen AI 1.9 docs mention both 0.14 and 0.18).

use std::ffi::{c_char, CStr, CString};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use libloading::Library;

use crate::{load_library, Backend};

#[repr(C)]
struct Opaque {
    _private: [u8; 0],
}

/// `OgaResult*`: null on success, otherwise an error object.
type OgaResult = *mut Opaque;

type CreateConfig = unsafe extern "C" fn(*const c_char, *mut *mut Opaque) -> OgaResult;
type ConfigClearProviders = unsafe extern "C" fn(*mut Opaque) -> OgaResult;
type ConfigAppendProvider = unsafe extern "C" fn(*mut Opaque, *const c_char) -> OgaResult;
type CreateModelFromConfig = unsafe extern "C" fn(*const Opaque, *mut *mut Opaque) -> OgaResult;
type CreateTokenizer = unsafe extern "C" fn(*const Opaque, *mut *mut Opaque) -> OgaResult;
type CreateSequences = unsafe extern "C" fn(*mut *mut Opaque) -> OgaResult;
type TokenizerEncode = unsafe extern "C" fn(*const Opaque, *const c_char, *mut Opaque) -> OgaResult;
type SequencesGetSequenceCount = unsafe extern "C" fn(*const Opaque, usize) -> usize;
type CreateGeneratorParams = unsafe extern "C" fn(*const Opaque, *mut *mut Opaque) -> OgaResult;
type GeneratorParamsSetSearchNumber = unsafe extern "C" fn(*mut Opaque, *const c_char, f64) -> OgaResult;
type GeneratorParamsSetSearchBool = unsafe extern "C" fn(*mut Opaque, *const c_char, bool) -> OgaResult;
type CreateGenerator = unsafe extern "C" fn(*const Opaque, *const Opaque, *mut *mut Opaque) -> OgaResult;
type GeneratorAppendTokenSequences = unsafe extern "C" fn(*mut Opaque, *const Opaque) -> OgaResult;
type GeneratorIsDone = unsafe extern "C" fn(*const Opaque) -> bool;
type GeneratorGenerateNextToken = unsafe extern "C" fn(*mut Opaque) -> OgaResult;
type GeneratorGetNextTokens = unsafe extern "C" fn(*const Opaque, *mut *const i32, *mut usize) -> OgaResult;
type CreateTokenizerStream = unsafe extern "C" fn(*const Opaque, *mut *mut Opaque) -> OgaResult;
type TokenizerStreamDecode = unsafe extern "C" fn(*mut Opaque, i32, *mut *const c_char) -> OgaResult;
type ResultGetError = unsafe extern "C" fn(*const Opaque) -> *const c_char;
type Destroy = unsafe extern "C" fn(*mut Opaque);

/// Longest prompt accepted, in tokens. AMD's NPU models prefill in buckets up to 4096 tokens with
/// chunked context beyond that; Meetily's model entry keeps prompts within its context size.
const MAX_LENGTH: usize = 8192;
/// Response budget.
pub const MAX_RESPONSE: u32 = 1024;

pub struct Oga {
    create_config: CreateConfig,
    config_clear_providers: Option<ConfigClearProviders>,
    config_append_provider: Option<ConfigAppendProvider>,
    create_model_from_config: CreateModelFromConfig,
    create_tokenizer: CreateTokenizer,
    create_sequences: CreateSequences,
    tokenizer_encode: TokenizerEncode,
    sequences_get_sequence_count: SequencesGetSequenceCount,
    create_generator_params: CreateGeneratorParams,
    params_set_search_number: GeneratorParamsSetSearchNumber,
    params_set_search_bool: GeneratorParamsSetSearchBool,
    create_generator: CreateGenerator,
    generator_append_token_sequences: GeneratorAppendTokenSequences,
    generator_is_done: GeneratorIsDone,
    generator_generate_next_token: GeneratorGenerateNextToken,
    generator_get_next_tokens: GeneratorGetNextTokens,
    create_tokenizer_stream: CreateTokenizerStream,
    tokenizer_stream_decode: TokenizerStreamDecode,
    result_get_error: ResultGetError,
    destroy_result: Destroy,
    destroy_config: Destroy,
    destroy_model: Destroy,
    destroy_tokenizer: Destroy,
    destroy_sequences: Destroy,
    destroy_generator_params: Destroy,
    destroy_generator: Destroy,
    destroy_tokenizer_stream: Destroy,
    model: *mut Opaque,
    tokenizer: *mut Opaque,
    // Declared last so it is dropped after the model is destroyed (see Drop).
    _lib: Library,
}

/// Folder (under the helper's folder) that may hold AMD's runtime DLLs.
pub const RUNTIME_SUBDIR: &str = "ryzenai";

/// The folder holding onnxruntime-genai.dll, in search order (see the module docs).
fn runtime_dir(helper_dir: &Path) -> Result<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dir) = std::env::var_os("MEETILY_RYZENAI_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    candidates.push(helper_dir.join(RUNTIME_SUBDIR));
    if let Some(install) = std::env::var_os("RYZEN_AI_INSTALLATION_PATH") {
        candidates.push(PathBuf::from(install).join("deployment"));
    }
    candidates
        .iter()
        .find(|dir| dir.join("onnxruntime-genai.dll").exists())
        .cloned()
        .ok_or_else(|| {
            anyhow!(
                "AMD Ryzen AI Software is not installed (looked for onnxruntime-genai.dll in {}). \
Install Ryzen AI Software 1.9 from AMD, then restart Meetily",
                candidates.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
            )
        })
}

impl Oga {
    pub fn load(dir: &Path) -> Result<Self> {
        let runtime = runtime_dir(dir)?;
        eprintln!("npu-llm-helper: using the ONNX Runtime GenAI runtime in {}", runtime.display());
        let lib = load_library(&runtime.join("onnxruntime-genai.dll"))
            .context("loading AMD's onnxruntime-genai.dll")?;
        unsafe {
            Ok(Self {
                create_config: *lib.get(b"OgaCreateConfig\0")?,
                config_clear_providers: lib.get(b"OgaConfigClearProviders\0").ok().map(|s| *s),
                config_append_provider: lib.get(b"OgaConfigAppendProvider\0").ok().map(|s| *s),
                create_model_from_config: *lib.get(b"OgaCreateModelFromConfig\0")?,
                create_tokenizer: *lib.get(b"OgaCreateTokenizer\0")?,
                create_sequences: *lib.get(b"OgaCreateSequences\0")?,
                tokenizer_encode: *lib.get(b"OgaTokenizerEncode\0")?,
                sequences_get_sequence_count: *lib.get(b"OgaSequencesGetSequenceCount\0")?,
                create_generator_params: *lib.get(b"OgaCreateGeneratorParams\0")?,
                params_set_search_number: *lib.get(b"OgaGeneratorParamsSetSearchNumber\0")?,
                params_set_search_bool: *lib.get(b"OgaGeneratorParamsSetSearchBool\0")?,
                create_generator: *lib.get(b"OgaCreateGenerator\0")?,
                generator_append_token_sequences: *lib.get(b"OgaGenerator_AppendTokenSequences\0")?,
                generator_is_done: *lib.get(b"OgaGenerator_IsDone\0")?,
                generator_generate_next_token: *lib.get(b"OgaGenerator_GenerateNextToken\0")?,
                generator_get_next_tokens: *lib.get(b"OgaGenerator_GetNextTokens\0")?,
                create_tokenizer_stream: *lib.get(b"OgaCreateTokenizerStream\0")?,
                tokenizer_stream_decode: *lib.get(b"OgaTokenizerStreamDecode\0")?,
                result_get_error: *lib.get(b"OgaResultGetError\0")?,
                destroy_result: *lib.get(b"OgaDestroyResult\0")?,
                destroy_config: *lib.get(b"OgaDestroyConfig\0")?,
                destroy_model: *lib.get(b"OgaDestroyModel\0")?,
                destroy_tokenizer: *lib.get(b"OgaDestroyTokenizer\0")?,
                destroy_sequences: *lib.get(b"OgaDestroySequences\0")?,
                destroy_generator_params: *lib.get(b"OgaDestroyGeneratorParams\0")?,
                destroy_generator: *lib.get(b"OgaDestroyGenerator\0")?,
                destroy_tokenizer_stream: *lib.get(b"OgaDestroyTokenizerStream\0")?,
                model: std::ptr::null_mut(),
                tokenizer: std::ptr::null_mut(),
                _lib: lib,
            })
        }
    }

    /// Turn an `OgaResult*` into a Rust error, freeing it.
    fn check(&self, result: OgaResult, what: &str) -> Result<()> {
        if result.is_null() {
            return Ok(());
        }
        let message = unsafe {
            let text = (self.result_get_error)(result);
            let message = if text.is_null() { "unknown error".to_string() } else { CStr::from_ptr(text).to_string_lossy().into_owned() };
            (self.destroy_result)(result);
            message
        };
        Err(anyhow!("{}: {}", what, message))
    }

    fn unload(&mut self) {
        unsafe {
            if !self.tokenizer.is_null() {
                (self.destroy_tokenizer)(self.tokenizer);
                self.tokenizer = std::ptr::null_mut();
            }
            if !self.model.is_null() {
                (self.destroy_model)(self.model);
                self.model = std::ptr::null_mut();
            }
        }
    }
}

/// Owns an OGA object and frees it on every exit path.
struct Guard {
    ptr: *mut Opaque,
    destroy: Destroy,
}

impl Drop for Guard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.destroy)(self.ptr) };
        }
    }
}

impl Backend for Oga {
    fn load_model(&mut self, model: &Path) -> Result<String> {
        self.unload();
        let started = Instant::now();
        let path = CString::new(model.to_string_lossy().as_bytes())?;
        let mut config = std::ptr::null_mut();
        self.check(unsafe { (self.create_config)(path.as_ptr(), &mut config) }, "reading genai_config.json")?;
        let config = Guard { ptr: config, destroy: self.destroy_config };
        let forced = std::env::var("MEETILY_OGA_PROVIDER").ok().filter(|p| !p.is_empty());
        if let Some(provider) = forced.as_deref() {
            let (Some(clear), Some(append)) = (self.config_clear_providers, self.config_append_provider) else {
                bail!("this onnxruntime-genai cannot override providers");
            };
            self.check(unsafe { clear(config.ptr) }, "clearing providers")?;
            if provider != "cpu" {
                let name = CString::new(provider)?;
                self.check(unsafe { append(config.ptr, name.as_ptr()) }, "selecting provider")?;
            }
        }
        let mut model_ptr = std::ptr::null_mut();
        self.check(unsafe { (self.create_model_from_config)(config.ptr, &mut model_ptr) }, "loading the model")?;
        self.model = model_ptr;
        let mut tokenizer = std::ptr::null_mut();
        if let Err(error) = self.check(unsafe { (self.create_tokenizer)(self.model, &mut tokenizer) }, "loading the tokenizer") {
            self.unload();
            return Err(error);
        }
        self.tokenizer = tokenizer;
        // The model's config names its execution provider ("RyzenAI" for AMD's NPU models).
        let configured = std::fs::read_to_string(model.join("genai_config.json")).unwrap_or_default();
        let device = match forced.as_deref() {
            Some("cpu") => "CPU (onnxruntime-genai)".to_string(),
            Some(other) => other.to_string(),
            None if configured.contains("\"RyzenAI\"") => "AMD NPU (Ryzen AI, experimental)".to_string(),
            None => "CPU (onnxruntime-genai)".to_string(),
        };
        eprintln!("npu-llm-helper: {} model ready in {:.1} s", device, started.elapsed().as_secs_f64());
        Ok(device)
    }

    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String> {
        if self.model.is_null() {
            bail!("no model loaded");
        }
        let text = CString::new(prompt).context("prompt contains a NUL byte")?;
        let mut sequences = std::ptr::null_mut();
        self.check(unsafe { (self.create_sequences)(&mut sequences) }, "allocating sequences")?;
        let sequences = Guard { ptr: sequences, destroy: self.destroy_sequences };
        self.check(unsafe { (self.tokenizer_encode)(self.tokenizer, text.as_ptr(), sequences.ptr) }, "tokenizing")?;
        let prompt_tokens = unsafe { (self.sequences_get_sequence_count)(sequences.ptr, 0) };
        if prompt_tokens + 1 >= MAX_LENGTH {
            bail!("prompt is {} tokens; the limit is {}", prompt_tokens, MAX_LENGTH);
        }
        let max_length = (prompt_tokens + max_tokens).min(MAX_LENGTH);

        let mut params = std::ptr::null_mut();
        self.check(unsafe { (self.create_generator_params)(self.model, &mut params) }, "creating generator parameters")?;
        let params = Guard { ptr: params, destroy: self.destroy_generator_params };
        let key = CString::new("max_length")?;
        self.check(unsafe { (self.params_set_search_number)(params.ptr, key.as_ptr(), max_length as f64) }, "setting max_length")?;
        // Greedy decoding, as on the other NPUs: the most faithful summaries.
        let key = CString::new("do_sample")?;
        self.check(unsafe { (self.params_set_search_bool)(params.ptr, key.as_ptr(), false) }, "setting do_sample")?;

        let mut generator = std::ptr::null_mut();
        self.check(unsafe { (self.create_generator)(self.model, params.ptr, &mut generator) }, "creating the generator")?;
        let generator = Guard { ptr: generator, destroy: self.destroy_generator };
        let started = Instant::now();
        self.check(unsafe { (self.generator_append_token_sequences)(generator.ptr, sequences.ptr) }, "prefill")?;
        let mut stream = std::ptr::null_mut();
        self.check(unsafe { (self.create_tokenizer_stream)(self.tokenizer, &mut stream) }, "creating the detokenizer")?;
        let stream = Guard { ptr: stream, destroy: self.destroy_tokenizer_stream };

        let mut output = String::new();
        let mut generated = 0usize;
        let mut first_token = None;
        while !unsafe { (self.generator_is_done)(generator.ptr) } && generated < max_tokens {
            self.check(unsafe { (self.generator_generate_next_token)(generator.ptr) }, "generating")?;
            let mut tokens: *const i32 = std::ptr::null();
            let mut count = 0usize;
            self.check(unsafe { (self.generator_get_next_tokens)(generator.ptr, &mut tokens, &mut count) }, "reading tokens")?;
            if count == 0 || tokens.is_null() {
                break;
            }
            let token = unsafe { *tokens };
            let mut piece: *const c_char = std::ptr::null();
            self.check(unsafe { (self.tokenizer_stream_decode)(stream.ptr, token, &mut piece) }, "decoding")?;
            if !piece.is_null() {
                output.push_str(&unsafe { CStr::from_ptr(piece) }.to_string_lossy());
            }
            generated += 1;
            first_token.get_or_insert_with(|| started.elapsed());
        }
        let total = started.elapsed().as_secs_f64();
        let ttft = first_token.map(|d| d.as_secs_f64()).unwrap_or(total);
        eprintln!(
            "npu-llm-helper: {} prompt tokens, first token after {:.1} s, {} tokens at {:.1} tok/s",
            prompt_tokens,
            ttft,
            generated,
            generated.saturating_sub(1) as f64 / (total - ttft).max(1e-3)
        );
        Ok(output)
    }
}

impl Drop for Oga {
    fn drop(&mut self) {
        self.unload();
    }
}
