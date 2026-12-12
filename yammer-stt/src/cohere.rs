//! Cohere Transcribe 2.0 Nano (int8 ONNX) through parakeet-rs and ONNX Runtime.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use parakeet_rs::{CohereASR, ExecutionConfig, ExecutionProvider, TranscriptMode};
use tracing::{info, warn};

/// Sample rate the model expects.
pub const SAMPLE_RATE: u32 = 16_000;

/// Default model: the parakeet-rs ONNX export of Cohere Nano, as `owner/repo/subdir`.
pub const DEFAULT_MODEL: &str = "altunenes/parakeet-rs/cohere-transcribe-2.0-nano";

/// The int8 files parakeet-rs loads when they are present. The fp32 files are not needed.
const MODEL_FILES: &[&str] = &[
    "tokenizer.json",
    "encoder_model_quantized.onnx",
    "encoder_model_quantized.onnx.data",
    "decoder_model_merged_quantized.onnx",
    "decoder_model_merged_quantized.onnx.data",
];

const CPU_THREADS: usize = 4;

/// Library directories for the CUDA execution provider, baked in at build time by
/// install.sh and overridable at run time. ONNX Runtime's CUDA provider needs CUDA 13
/// and cuDNN 9, which are not on the default library path on iris.
const CUDA_LIB_ENV: &str = "YAMMER_CUDA_LIB_DIR";
const CUDNN_LIB_ENV: &str = "YAMMER_CUDNN_LIB_DIR";

const PROVIDER_LIBS: &[&str] = &["libonnxruntime_providers_shared.so", "libonnxruntime_providers_cuda.so"];

/// Which device the model runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cuda,
    Cpu,
}

pub struct CohereTranscriber {
    asr: CohereASR,
    device: Device,
}

impl CohereTranscriber {
    /// Load the model. `model` is a local directory, or `owner/repo[/subdir]` on Hugging
    /// Face, downloaded on first use into the Hugging Face cache.
    /// Uses CUDA when its libraries load, and the CPU otherwise.
    pub fn new(model: &str) -> Result<Self> {
        let dir = resolve_model_dir(model)?;
        let device = if cuda_libraries_loaded() { Device::Cuda } else { Device::Cpu };
        Self::with_device(&dir, device)
    }

    pub fn with_device(dir: &Path, device: Device) -> Result<Self> {
        info!("Loading Cohere Transcribe from {} on {:?}", dir.display(), device);
        let mut config = ExecutionConfig::new()
            .with_environment(ort_environment()?)
            .with_intra_threads(CPU_THREADS);
        if device == Device::Cuda {
            // If the provider fails to register here, ONNX Runtime logs a warning and
            // runs on the CPU.
            config = config.with_execution_provider(ExecutionProvider::Cuda);
        }
        let asr = CohereASR::from_pretrained(dir, Some(config))
            .with_context(|| format!("Failed to load Cohere Transcribe from {}", dir.display()))?;
        let mut me = Self { asr, device };

        // The first decode on CUDA initialises kernels and allocators; take that hit now.
        let t0 = Instant::now();
        me.transcribe(&vec![0.0; SAMPLE_RATE as usize])?;
        info!("Cohere Transcribe ready (warm-up {:.2}s)", t0.elapsed().as_secs_f64());
        Ok(me)
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// Transcribe 16 kHz mono audio: punctuated, cased English.
    pub fn transcribe(&mut self, pcm_16k: &[f32]) -> Result<String> {
        let result = self
            .asr
            .transcribe(pcm_16k, Some("en"), TranscriptMode::Verbatim, None)
            .context("Cohere transcription failed")?;
        Ok(result.text.trim().to_string())
    }
}

/// ONNX Runtime allows one environment per process, and the app reloads the model
/// without restarting, so every load shares this one.
fn ort_environment() -> Result<parakeet_rs::ort::environment::Environment> {
    static ENV: std::sync::Mutex<Option<parakeet_rs::ort::environment::Environment>> =
        std::sync::Mutex::new(None);
    let mut env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if env.is_none() {
        *env = Some(
            parakeet_rs::ort::init()
                .build()
                .context("Failed to create the ONNX Runtime environment")?,
        );
    }
    Ok(env.clone().expect("set above"))
}

/// A local directory as is; otherwise download `owner/repo[/subdir]` from Hugging Face.
fn resolve_model_dir(model: &str) -> Result<PathBuf> {
    let local = Path::new(model);
    if local.is_dir() {
        return Ok(local.to_path_buf());
    }
    let (repo, subdir) = split_model_spec(model)?;
    info!("Fetching {repo} {subdir} from Hugging Face (cached after the first run)");
    let api = hf_hub::api::sync::Api::new().context("Failed to create Hugging Face API client")?;
    let repo_api = api.model(repo.clone());
    let mut dir = None;
    for file in MODEL_FILES {
        let remote = if subdir.is_empty() { file.to_string() } else { format!("{subdir}/{file}") };
        let path = repo_api
            .get(&remote)
            .with_context(|| format!("Failed to download {remote} from {repo}"))?;
        dir = path.parent().map(Path::to_path_buf);
    }
    dir.context("No model files")
}

/// `owner/repo/sub/dir` into (`owner/repo`, `sub/dir`).
fn split_model_spec(model: &str) -> Result<(String, String)> {
    let parts: Vec<&str> = model.split('/').filter(|p| !p.is_empty()).collect();
    if parts.len() < 2 {
        bail!("Model '{model}' is neither a directory nor owner/repo[/subdir]");
    }
    Ok((format!("{}/{}", parts[0], parts[1]), parts[2..].join("/")))
}

/// Preload CUDA and cuDNN from the configured directories so the CUDA provider can find
/// them. False means run on the CPU.
fn cuda_libraries_loaded() -> bool {
    let dir = |env: &str, baked: Option<&'static str>| {
        std::env::var(env).ok().or(baked.map(str::to_string)).filter(|d| !d.is_empty())
    };
    let cuda = dir(CUDA_LIB_ENV, option_env!("YAMMER_CUDA_LIB_DIR"));
    let cudnn = dir(CUDNN_LIB_ENV, option_env!("YAMMER_CUDNN_LIB_DIR"));
    let (Some(cuda), Some(cudnn)) = (cuda, cudnn) else {
        info!("{CUDA_LIB_ENV} / {CUDNN_LIB_ENV} not set; transcribing on the CPU");
        return false;
    };
    // ONNX Runtime loads its CUDA provider from beside the executable, and quietly runs
    // on the CPU when it isn't there.
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let missing: Vec<&str> = PROVIDER_LIBS
        .iter()
        .copied()
        .filter(|lib| !exe_dir.as_ref().is_some_and(|d| d.join(lib).exists()))
        .collect();
    if !missing.is_empty() {
        warn!("{missing:?} not found beside the executable; transcribing on the CPU");
        return false;
    }
    match parakeet_rs::ort::ep::cuda::preload_dylibs(Some(Path::new(&cuda)), Some(Path::new(&cudnn))) {
        Ok(()) => true,
        Err(e) => {
            warn!("CUDA libraries did not load ({e}); transcribing on the CPU");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_spec_splits_repo_from_subdir() {
        let (repo, sub) = split_model_spec(DEFAULT_MODEL).unwrap();
        assert_eq!(repo, "altunenes/parakeet-rs");
        assert_eq!(sub, "cohere-transcribe-2.0-nano");
    }

    #[test]
    fn model_spec_without_subdir() {
        let (repo, sub) = split_model_spec("owner/repo").unwrap();
        assert_eq!((repo.as_str(), sub.as_str()), ("owner/repo", ""));
    }

    #[test]
    fn model_spec_needs_owner_and_repo() {
        assert!(split_model_spec("base.en").is_err());
    }
}
