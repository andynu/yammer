//! yammer-stt: speech-to-text with Cohere Transcribe 2.0 Nano (int8 ONNX, parakeet-rs)
//!
//! The model is downloaded from Hugging Face on first use and cached in
//! ~/.cache/huggingface/. Live text comes from re-decoding the phrase in progress
//! ([`LivePreview`]); the final text from one decode of the whole recording.

pub mod cohere;
pub mod live;
pub mod wav;

pub use cohere::{CohereTranscriber, DEFAULT_MODEL, Device, SAMPLE_RATE};
pub use live::LivePreview;
pub use wav::load_wav_16k;
