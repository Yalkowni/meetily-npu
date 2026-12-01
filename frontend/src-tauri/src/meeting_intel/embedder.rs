//! Text embeddings for "Ask your meetings": multilingual-e5-small (MIT, 384 dimensions, ~100
//! languages, matching Parakeet v3's 25) as an int8 ONNX model on the CPU through the app's ONNX
//! Runtime. Downloaded once (~135 MB) and verified by size and SHA-256.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{anyhow, Context, Result};
use ndarray::Array2;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

/// Identifies the vectors stored in the index; changing the model invalidates them.
pub const MODEL_ID: &str = "multilingual-e5-small-qint8@614241f";
pub const DIMENSIONS: usize = 384;
/// e5 was trained on passages of up to 512 tokens; ~256 keeps indexing fast and is plenty for
/// the ~120-word transcript passages.
const MAX_TOKENS: usize = 256;

const REVISION: &str = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3";
const FILES: &[(&str, &str, u64, &str)] = &[
    ("onnx/model_qint8_avx512_vnni.onnx", "e5-small-qint8.onnx", 118_346_824, "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88"),
    ("tokenizer.json", "e5-small-tokenizer.json", 17_082_730, "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
];

pub fn model_dir(models_dir: &Path) -> PathBuf {
    models_dir.join("search")
}

pub fn is_downloaded(models_dir: &Path) -> bool {
    FILES.iter().all(|(_, name, size, _)| std::fs::metadata(model_dir(models_dir).join(name)).map_or(false, |m| m.len() == *size))
}

/// Download the model files that are missing, verifying size and SHA-256.
pub async fn ensure_downloaded(models_dir: &Path, progress: impl Fn(u64, u64)) -> Result<()> {
    let dir = model_dir(models_dir);
    tokio::fs::create_dir_all(&dir).await?;
    let total: u64 = FILES.iter().map(|f| f.2).sum();
    let mut done = 0u64;
    for (remote, name, size, sha) in FILES {
        let path = dir.join(name);
        if std::fs::metadata(&path).map_or(false, |m| m.len() == *size) {
            done += size;
            continue;
        }
        let partial = path.with_extension("part");
        let mut response = reqwest::get(format!("{}/{}", REVISION, remote)).await?.error_for_status()?;
        let mut file = tokio::fs::File::create(&partial).await?;
        let mut hasher = Sha256::new();
        let mut received = 0u64;
        while let Some(chunk) = response.chunk().await? {
            received += chunk.len() as u64;
            if received > *size {
                break;
            }
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
            progress(done + received, total);
        }
        file.flush().await?;
        drop(file);
        let digest = format!("{:x}", hasher.finalize());
        if received != *size || digest != *sha {
            let _ = tokio::fs::remove_file(&partial).await;
            return Err(anyhow!("{} failed verification ({} bytes, sha256 {})", name, received, digest));
        }
        tokio::fs::rename(&partial, &path).await?;
        done += size;
    }
    Ok(())
}

pub struct Embedder {
    session: Session,
    tokenizer: tokenizers::Tokenizer,
}

static EMBEDDER: Mutex<Option<Embedder>> = Mutex::new(None);

impl Embedder {
    fn load(models_dir: &Path) -> Result<Self> {
        let dir = model_dir(models_dir);
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 4));
        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .with_config_entry("session.intra_op.allow_spinning", "0")?
            .commit_from_file(dir.join(FILES[0].1))
            .context("loading the embedding model")?;
        let mut tokenizer = tokenizers::Tokenizer::from_file(dir.join(FILES[1].1)).map_err(|e| anyhow!("loading the tokenizer: {}", e))?;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams { max_length: MAX_TOKENS, ..Default::default() }))
            .map_err(|e| anyhow!("{}", e))?;
        tokenizer.with_padding(Some(tokenizers::PaddingParams::default()));
        Ok(Self { session, tokenizer })
    }

    /// L2-normalized mean-pooled embeddings. e5 expects "query: " / "passage: " prefixes.
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let encodings = self.tokenizer.encode_batch(texts.to_vec(), true).map_err(|e| anyhow!("tokenizing: {}", e))?;
        let batch = encodings.len();
        let len = encodings.iter().map(|e| e.get_ids().len()).max().unwrap_or(1).max(1);
        let mut ids = Array2::<i64>::zeros((batch, len));
        let mut mask = Array2::<i64>::zeros((batch, len));
        let types = Array2::<i64>::zeros((batch, len));
        for (row, encoding) in encodings.iter().enumerate() {
            for (col, (&id, &m)) in encoding.get_ids().iter().zip(encoding.get_attention_mask()).enumerate() {
                ids[[row, col]] = id as i64;
                mask[[row, col]] = m as i64;
            }
        }
        let outputs = self.session.run(ort::inputs![
            "input_ids" => TensorRef::from_array_view(ids.view())?,
            "attention_mask" => TensorRef::from_array_view(mask.view())?,
            "token_type_ids" => TensorRef::from_array_view(types.view())?,
        ])?;
        let hidden = outputs["last_hidden_state"].try_extract_array::<f32>()?;
        let mut vectors = Vec::with_capacity(batch);
        for row in 0..batch {
            let mut sum = vec![0f32; DIMENSIONS];
            let mut count = 0f32;
            for col in 0..len {
                if mask[[row, col]] == 0 {
                    continue;
                }
                count += 1.0;
                for (d, value) in sum.iter_mut().enumerate() {
                    *value += hidden[[row, col, d]];
                }
            }
            let norm = sum.iter().map(|v| (v / count.max(1.0)).powi(2)).sum::<f32>().sqrt().max(1e-12);
            vectors.push(sum.iter().map(|v| v / count.max(1.0) / norm).collect());
        }
        Ok(vectors)
    }
}

/// Embed texts with the shared model, loading it on first use (blocking: call off the UI thread).
pub fn embed(models_dir: &Path, texts: &[String]) -> Result<Vec<Vec<f32>>> {
    let mut guard = EMBEDDER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(Embedder::load(models_dir)?);
    }
    let embedder = guard.as_mut().expect("loaded above");
    // Small batches keep padding waste and peak memory low.
    let mut out = Vec::with_capacity(texts.len());
    for batch in texts.chunks(16) {
        out.extend(embedder.embed(batch)?);
    }
    Ok(out)
}

pub fn to_bytes(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
