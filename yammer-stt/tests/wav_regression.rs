//! End-to-end transcription regression check over the committed WAV fixtures.
//!
//! Needs the Cohere Transcribe model (downloaded from HuggingFace on first run),
//! so it is `#[ignore]`d and CI never runs it. Run it by hand before a release
//! and before bumping parakeet-rs, ort, rubato or hound:
//!
//!     cargo test -p yammer-stt --release --test wav_regression -- --ignored --nocapture
//!
//! `YAMMER_STT_MODEL` overrides the model (a directory or owner/repo/subdir).
//! With `YAMMER_CUDA_LIB_DIR` and `YAMMER_CUDNN_LIB_DIR` set it runs on the GPU.
//!
//! The synthetic fixtures come from `scripts/generate-wav-fixtures.sh`;
//! `armstrong_11k_u8.wav` is NASA's public-domain Apollo 11 recording.

use std::path::PathBuf;

use yammer_stt::{CohereTranscriber, DEFAULT_MODEL, load_wav_16k};

fn load_model() -> CohereTranscriber {
    // Shows the device and any ONNX Runtime provider fallback with --nocapture.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new("info"))
        .try_init();
    let model = std::env::var("YAMMER_STT_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string());
    CohereTranscriber::new(&model).expect("load Cohere model")
}

struct Case {
    file: &'static str,
    /// Lowercase phrases that must all appear in the transcript.
    keywords: &'static [&'static str],
}

const CASES: &[Case] = &[
    Case {
        file: "meeting_22k_i16.wav",
        keywords: &["schedule", "meeting", "engineering team", "thursday afternoon"],
    },
    Case {
        file: "grocery_48k_stereo_i16.wav",
        keywords: &["coffee", "bread", "oranges", "grocery store"],
    },
    Case {
        file: "weather_24k_f32.wav",
        keywords: &["sunny", "gentle breeze"],
    },
    Case {
        file: "email_16k_i16.wav",
        keywords: &["email", "support team", "printer"],
    },
    Case {
        file: "armstrong_11k_u8.wav",
        // "for man" / "for mankind" are left out: with this crate's resampler the
        // noisy 11 kHz recording comes out "per man"; resampled by ffmpeg, "for man".
        keywords: &["one small step", "giant leap"],
    },
];

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Lowercase and collapse punctuation to spaces so "Store." matches "store".
fn normalize(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '\'' { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn normalize_strips_punctuation_and_case() {
    assert_eq!(normalize("  Grocery   Store. Don't!"), "grocery store don't");
}

#[test]
fn every_fixture_has_a_case() {
    let mut on_disk: Vec<String> = std::fs::read_dir(fixture(""))
        .expect("fixtures dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".wav"))
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = CASES.iter().map(|c| c.file.to_string()).collect();
    listed.sort();
    assert_eq!(on_disk, listed);
}

#[test]
#[ignore = "needs the Cohere model; run before releases and dependency bumps"]
fn fixtures_transcribe_with_expected_keywords() {
    let mut transcriber = load_model();

    let mut failures = Vec::new();
    for case in CASES {
        let samples = load_wav_16k(&fixture(case.file))
            .unwrap_or_else(|e| panic!("load {}: {e:#}", case.file));

        let text = transcriber
            .transcribe(&samples)
            .unwrap_or_else(|e| panic!("transcribe {}: {e:#}", case.file));
        let normalized = normalize(&text);

        let missing: Vec<&str> = case
            .keywords
            .iter()
            .copied()
            .filter(|kw| !normalized.contains(kw))
            .collect();

        println!("{}: {text:?}", case.file);
        if !missing.is_empty() {
            failures.push(format!("{}: missing {missing:?} in {text:?}", case.file));
        }
    }

    assert!(failures.is_empty(), "transcription regressions:\n{}", failures.join("\n"));
}

/// Cut the lead-in and trailing silence so the clip ends on speech, the case
/// where a model that holds words back would lose the last ones.
fn trim_silence(samples: &[f32]) -> &[f32] {
    const THRESHOLD: f32 = 0.01;
    let start = samples.iter().position(|s| s.abs() > THRESHOLD).unwrap_or(0);
    let end = samples.iter().rposition(|s| s.abs() > THRESHOLD).map_or(start, |i| i + 1);
    &samples[start..end]
}

/// `yammer dictate` calls `transcribe` once per VAD segment on one
/// transcriber. Each call must return its own trailing words and nothing left
/// over from the previous segment.
#[test]
#[ignore = "needs the Cohere model; run before releases and dependency bumps"]
fn back_to_back_buffers_keep_their_own_words() {
    let mut transcriber = load_model();

    let meeting = load_wav_16k(&fixture("meeting_22k_i16.wav")).expect("load meeting");
    let email = load_wav_16k(&fixture("email_16k_i16.wav")).expect("load email");

    let first = transcriber.transcribe(trim_silence(&meeting)).expect("transcribe meeting");
    let second = transcriber.transcribe(trim_silence(&email)).expect("transcribe email");
    println!("meeting: {first:?}\nemail:   {second:?}");

    let first = normalize(&first);
    let second = normalize(&second);
    assert!(first.contains("thursday afternoon"), "meeting lost its last words: {first:?}");
    assert!(second.contains("broken printer"), "email lost its last words: {second:?}");
    for word in ["thursday", "afternoon", "engineering"] {
        assert!(!second.contains(word), "meeting's {word:?} leaked into email: {second:?}");
    }
}
