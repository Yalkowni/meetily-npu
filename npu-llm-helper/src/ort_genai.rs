//! Snapdragon backend: ONNX Runtime GenAI (onnxruntime-genai.dll, Microsoft.ML.OnnxRuntimeGenAI.QNN
//! 0.13.1, win-arm64) through its C API. The model folder's `genai_config.json` routes the
//! transformer stages (QNN context binaries) to the Hexagon NPU through the QNN execution
//! provider; embeddings and the LM head run on the CPU.
//!
//! onnxruntime-genai.dll imports onnxruntime.dll at load time. The app already ships ONNX Runtime
//! 1.24.4 with QNN next to its main executable (for the speech engine), which is exactly what
//! GenAI-QNN 0.13.1 is built against, so that copy is loaded first by full path and reused. This
//! also keeps Windows' own System32\onnxruntime.dll (an older version) out of the process.

use std::ffi::{c_char, CStr, CString};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use libloading::Library;

use crate::{load_library, Backend};

#[repr(C)]
struct Opaque {
    _private: [u8; 0],
}
type R = *mut Opaque; // OgaResult*: null on success

type CreateModel = unsafe extern "C" fn(*const c_char, *mut *mut Opaque) -> R;
type Destroy = unsafe extern "C" fn(*mut Opaque);
type CreateTokenizer = unsafe extern "C" fn(*const Opaque, *mut *mut Opaque) -> R;
type CreateSequences = unsafe extern "C" fn(*mut *mut Opaque) -> R;
type TokenizerEncode = unsafe extern "C" fn(*const Opaque, *const c_char, *mut Opaque) -> R;
type SequencesCount = unsafe extern "C" fn(*const Opaque, usize) -> usize;
type CreateGeneratorParams = unsafe extern "C" fn(*const Opaque, *mut *mut Opaque) -> R;
type SetSearchNumber = unsafe extern "C" fn(*mut Opaque, *const c_char, f64) -> R;
type SetSearchBool = unsafe extern "C" fn(*mut Opaque, *const c_char, bool) -> R;
type CreateGenerator = unsafe extern "C" fn(*const Opaque, *const Opaque, *mut *mut Opaque) -> R;
type AppendTokenSequences = unsafe extern "C" fn(*mut Opaque, *const Opaque) -> R;
type GenerateNextToken = unsafe extern "C" fn(*mut Opaque) -> R;
type IsDone = unsafe extern "C" fn(*mut Opaque) -> bool;
type GetSequenceCount = unsafe extern "C" fn(*const Opaque, usize) -> usize;
type GetSequenceData = unsafe extern "C" fn(*const Opaque, usize) -> *const i32;
type TokenizerDecode = unsafe extern "C" fn(*const Opaque, *const i32, usize, *mut *const c_char) -> R;
type DestroyString = unsafe extern "C" fn(*const c_char);
type ResultGetError = unsafe extern "C" fn(*const Opaque) -> *const c_char;

/// Longest answer generated per request.
pub const MAX_RESPONSE: u32 = 1024;

pub struct OrtGenAi {
    _ort: Library,
    _lib: Library,
    create_model: CreateModel,
    destroy_model: Destroy,
    create_tokenizer: CreateTokenizer,
    destroy_tokenizer: Destroy,
    create_sequences: CreateSequences,
    destroy_sequences: Destroy,
    tokenizer_encode: TokenizerEncode,
    sequences_count: SequencesCount,
    create_params: CreateGeneratorParams,
    destroy_params: Destroy,
    set_search_number: SetSearchNumber,
    set_search_bool: SetSearchBool,
    create_generator: CreateGenerator,
    destroy_generator: Destroy,
    append_tokens: AppendTokenSequences,
    generate_next: GenerateNextToken,
    is_done: IsDone,
    get_count: GetSequenceCount,
    get_data: GetSequenceData,
    decode: TokenizerDecode,
    destroy_string: DestroyString,
    result_error: ResultGetError,
    destroy_result: Destroy,
    model: *mut Opaque,
    tokenizer: *mut Opaque,
}

fn ort_dir(helper_dir: &Path) -> PathBuf {
    if let Ok(dir) = std::env::var("MEETILY_ORT_DIR") {
        return PathBuf::from(dir);
    }
    // Installed: <app>\npu-llm\npu-llm-helper.exe and <app>\onnxruntime.dll.
    // Source tree: binaries\npu-llm\npu-llm-helper.exe and binaries\onnxruntime\onnxruntime.dll.
    let parent = helper_dir.parent().map(Path::to_path_buf).unwrap_or_else(|| helper_dir.to_path_buf());
    [parent.clone(), parent.join("onnxruntime")]
        .into_iter()
        .find(|dir| dir.join("onnxruntime.dll").exists())
        .unwrap_or(parent)
}

impl OrtGenAi {
    pub fn load(dir: &Path) -> Result<Self> {
        let ort = load_library(&ort_dir(dir).join("onnxruntime.dll"))?;
        let lib = load_library(&dir.join("onnxruntime-genai.dll"))?;
        unsafe {
            Ok(Self {
                create_model: *lib.get(b"OgaCreateModel\0")?,
                destroy_model: *lib.get(b"OgaDestroyModel\0")?,
                create_tokenizer: *lib.get(b"OgaCreateTokenizer\0")?,
                destroy_tokenizer: *lib.get(b"OgaDestroyTokenizer\0")?,
                create_sequences: *lib.get(b"OgaCreateSequences\0")?,
                destroy_sequences: *lib.get(b"OgaDestroySequences\0")?,
                tokenizer_encode: *lib.get(b"OgaTokenizerEncode\0")?,
                sequences_count: *lib.get(b"OgaSequencesGetSequenceCount\0")?,
                create_params: *lib.get(b"OgaCreateGeneratorParams\0")?,
                destroy_params: *lib.get(b"OgaDestroyGeneratorParams\0")?,
                set_search_number: *lib.get(b"OgaGeneratorParamsSetSearchNumber\0")?,
                set_search_bool: *lib.get(b"OgaGeneratorParamsSetSearchBool\0")?,
                create_generator: *lib.get(b"OgaCreateGenerator\0")?,
                destroy_generator: *lib.get(b"OgaDestroyGenerator\0")?,
                append_tokens: *lib.get(b"OgaGenerator_AppendTokenSequences\0")?,
                generate_next: *lib.get(b"OgaGenerator_GenerateNextToken\0")?,
                is_done: *lib.get(b"OgaGenerator_IsDone\0")?,
                get_count: *lib.get(b"OgaGenerator_GetSequenceCount\0")?,
                get_data: *lib.get(b"OgaGenerator_GetSequenceData\0")?,
                decode: *lib.get(b"OgaTokenizerDecode\0")?,
                destroy_string: *lib.get(b"OgaDestroyString\0")?,
                result_error: *lib.get(b"OgaResultGetError\0")?,
                destroy_result: *lib.get(b"OgaDestroyResult\0")?,
                _ort: ort,
                _lib: lib,
                model: std::ptr::null_mut(),
                tokenizer: std::ptr::null_mut(),
            })
        }
    }

    fn check(&self, result: R, what: &str) -> Result<()> {
        if result.is_null() {
            return Ok(());
        }
        let message = unsafe {
            let text = (self.result_error)(result);
            let message = if text.is_null() { String::new() } else { CStr::from_ptr(text).to_string_lossy().into_owned() };
            (self.destroy_result)(result);
            message
        };
        Err(anyhow!("{} failed: {}", what, message.trim()))
    }

    fn free_model(&mut self) {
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

impl Drop for OrtGenAi {
    fn drop(&mut self) {
        self.free_model();
    }
}

/// Frees a GenAI object when it goes out of scope.
struct Guard<'a>(*mut Opaque, &'a Destroy);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { (self.1)(self.0) };
        }
    }
}

impl Backend for OrtGenAi {
    fn load_model(&mut self, model: &Path) -> Result<String> {
        self.free_model();
        let started = Instant::now();
        let path = CString::new(model.to_string_lossy().as_bytes())?;
        unsafe {
            let mut model: *mut Opaque = std::ptr::null_mut();
            let result = (self.create_model)(path.as_ptr(), &mut model);
            self.check(result, "loading the model")?;
            self.model = model;
            let mut tokenizer: *mut Opaque = std::ptr::null_mut();
            let result = (self.create_tokenizer)(self.model, &mut tokenizer);
            self.check(result, "loading the tokenizer")?;
            self.tokenizer = tokenizer;
        }
        eprintln!("npu-llm-helper: QNN model ready in {:.1} s", started.elapsed().as_secs_f64());
        Ok("NPU".to_string())
    }

    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String> {
        if self.model.is_null() {
            bail!("no model loaded");
        }
        let prompt_c = CString::new(prompt.replace('\0', ""))?;
        unsafe {
            let mut sequences: *mut Opaque = std::ptr::null_mut();
            self.check((self.create_sequences)(&mut sequences), "creating sequences")?;
            let _sequences = Guard(sequences, &self.destroy_sequences);
            self.check((self.tokenizer_encode)(self.tokenizer, prompt_c.as_ptr(), sequences), "tokenizing")?;
            let prompt_tokens = (self.sequences_count)(sequences, 0);

            let mut params: *mut Opaque = std::ptr::null_mut();
            self.check((self.create_params)(self.model, &mut params), "creating generator params")?;
            let _params = Guard(params, &self.destroy_params);
            let max_length = (prompt_tokens + max_tokens.min(MAX_RESPONSE as usize)) as f64;
            self.check((self.set_search_number)(params, c"max_length".as_ptr(), max_length), "setting max_length")?;
            self.check((self.set_search_bool)(params, c"do_sample".as_ptr(), false), "setting greedy decoding")?;

            let mut generator: *mut Opaque = std::ptr::null_mut();
            self.check((self.create_generator)(self.model, params, &mut generator), "creating the generator")?;
            let _generator = Guard(generator, &self.destroy_generator);
            self.check((self.append_tokens)(generator, sequences), "processing the prompt")?;
            while !(self.is_done)(generator) {
                self.check((self.generate_next)(generator), "generating")?;
            }

            let count = (self.get_count)(generator, 0);
            let data = (self.get_data)(generator, 0);
            if data.is_null() || count <= prompt_tokens {
                return Ok(String::new());
            }
            let mut text: *const c_char = std::ptr::null();
            self.check((self.decode)(self.tokenizer, data.add(prompt_tokens), count - prompt_tokens, &mut text), "decoding")?;
            let answer = if text.is_null() { String::new() } else { CStr::from_ptr(text).to_string_lossy().into_owned() };
            if !text.is_null() {
                (self.destroy_string)(text);
            }
            Ok(answer)
        }
    }
}
