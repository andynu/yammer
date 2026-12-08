//! Dictation pipeline - coordinates audio capture, STT, LLM correction, and text output

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use yammer_audio::{AudioCapture, AudioResampler, SilentInputDetector, VadProcessor, Vad, KYUTAI_SAMPLE_RATE};
use yammer_ibus::{IbusEngine, IbusTarget};
use yammer_output::{TextOutput, OutputMethod};
use yammer_stt::{KyutaiTranscriber, KYUTAI_CHUNK_SAMPLES};
use yammer_llm::Corrector;

use crate::timing::StageTimings;

const MIC_MUTED: &str = "Microphone is muted (input is pure silence). Unmute it and try again.";

/// Pipeline state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineState {
    // Idle and Reloading are used as string values emitted to the frontend
    // even though they are not explicitly constructed in Rust code paths.
    #[allow(dead_code)]
    Idle,
    Listening,
    Correcting,
    Done,
    Error,
    Discarded,
    #[allow(dead_code)]
    Reloading,
}

impl PipelineState {
    pub fn as_str(&self) -> &'static str {
        match self {
            PipelineState::Idle => "idle",
            PipelineState::Listening => "listening",
            PipelineState::Correcting => "correcting",
            PipelineState::Done => "done",
            PipelineState::Error => "error",
            PipelineState::Discarded => "discarded",
            PipelineState::Reloading => "reloading",
        }
    }
}

/// Events emitted by the pipeline
#[derive(Debug, Clone)]
pub enum PipelineEvent {
    StateChanged(PipelineState),
    AudioLevel(f32),
    Transcript { text: String, is_partial: bool },
    Error(String),
}

/// Configuration for the pipeline
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// HuggingFace repo ID for the STT model (e.g. "kyutai/stt-1b-en_fr-candle")
    pub stt_model_repo: String,
    pub llm_model_path: Option<std::path::PathBuf>,
    pub use_llm_correction: bool,
    pub output_method: OutputMethod,
    /// Delay between keystrokes in milliseconds (for Type output method)
    pub typing_delay_ms: u32,
    pub vad_threshold: f64,
    pub audio_device: Option<String>,
    /// Maximum recording duration in seconds (0 = no limit)
    pub max_recording_seconds: u32,
    /// Seconds of continuous silence before auto-stopping recording (0 = disabled)
    pub silence_timeout_seconds: u32,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            stt_model_repo: "kyutai/stt-1b-en_fr-candle".to_string(),
            llm_model_path: None,
            use_llm_correction: false,
            output_method: OutputMethod::Type,
            typing_delay_ms: 0,
            vad_threshold: 0.01,
            audio_device: None,
            max_recording_seconds: 0,
            silence_timeout_seconds: 5,
        }
    }
}

/// The dictation pipeline
pub struct DictationPipeline {
    config: PipelineConfig,
    is_cancelled: Arc<AtomicBool>,
    /// If true, cancel completely without processing/outputting
    is_discarded: Arc<AtomicBool>,
    /// If true, press Enter after outputting the text
    is_submitted: Arc<AtomicBool>,
    transcriber: Option<KyutaiTranscriber>,
    corrector: Option<Arc<Corrector>>,
    event_tx: mpsc::Sender<PipelineEvent>,
    /// Pre-initialized audio capture to reduce keypress-to-listening latency
    audio_capture: Option<AudioCapture>,
    /// Window ID to refocus before text output (captured at activation time).
    /// Fallback only — tried after the IBus path below fails or is absent.
    target_window: Option<String>,
    /// Shared handle to the process's IBus engine, if one started successfully.
    /// `Arc` because it's shared across pipeline instances (idle-unload
    /// reload creates a fresh `DictationPipeline` without restarting IBus).
    ibus_engine: Arc<OnceLock<IbusEngine>>,
    /// Instance captured via `ibus_engine` at activation time (mirrors
    /// `target_window`, same capture-once/use-later semantics).
    ibus_target: Option<IbusTarget>,
    /// One-shot override for silence timeout (consumed by next run_blocking)
    silence_timeout_override: Option<u32>,
    /// When the user asked for this dictation (consumed by next run_blocking)
    requested_at: Option<Instant>,
    /// Hides Yammer's window if it holds keyboard focus; returns whether it
    /// did. On Wayland the window takes focus when shown, and both output
    /// paths deliver to whatever has focus.
    release_focus: Option<ReleaseFocus>,
}

pub type ReleaseFocus = Arc<dyn Fn() -> bool + Send + Sync>;

/// How long to wait for the compositor to hand focus back after hiding
/// Yammer's window, before committing anyway.
pub const FOCUS_RETURN_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);

impl DictationPipeline {
    /// Create a new pipeline with the given configuration
    pub fn new(config: PipelineConfig, event_tx: mpsc::Sender<PipelineEvent>) -> Self {
        Self {
            config,
            is_cancelled: Arc::new(AtomicBool::new(false)),
            is_discarded: Arc::new(AtomicBool::new(false)),
            is_submitted: Arc::new(AtomicBool::new(false)),
            transcriber: None,
            corrector: None,
            event_tx,
            audio_capture: None,
            target_window: None,
            ibus_engine: Arc::new(OnceLock::new()),
            ibus_target: None,
            silence_timeout_override: None,
            requested_at: None,
            release_focus: None,
        }
    }

    /// Set when the user asked for the next dictation (hotkey press), so the
    /// timing log covers keypress to listening. Defaults to run start.
    pub fn set_requested_at(&mut self, at: Instant) {
        self.requested_at = Some(at);
    }

    /// Set the target window to refocus before text output (xdotool fallback)
    pub fn set_target_window(&mut self, window_id: Option<String>) {
        self.target_window = window_id;
    }

    /// Set the shared IBus engine handle. Called once right after
    /// construction, from the same `Arc<OnceLock<IbusEngine>>` the app started
    /// at launch — `None` if IBus was unavailable this session.
    pub fn set_ibus_engine(&mut self, engine: Arc<OnceLock<IbusEngine>>) {
        self.ibus_engine = engine;
    }

    pub fn set_release_focus(&mut self, release: ReleaseFocus) {
        self.release_focus = Some(release);
    }

    /// Run the release hook and, if it hid the window, wait for focus to land
    /// back on the dictation target. Returns whether the hook released focus.
    fn release_focus_for_output(&self) -> bool {
        let since = self.ibus_engine.get().map(|e| e.focus_generation());
        let released = self.release_focus.as_ref().is_some_and(|release| release());
        if released {
            if let (Some(engine), Some(since)) = (self.ibus_engine.get(), since) {
                if !engine.wait_for_focus_in(since, FOCUS_RETURN_TIMEOUT) {
                    warn!("No focus_in within {:?} of hiding the window; outputting anyway", FOCUS_RETURN_TIMEOUT);
                }
            }
        }
        released
    }

    /// Set the instance captured at activation time (IBus primary path)
    pub fn set_ibus_target(&mut self, target: Option<IbusTarget>) {
        self.ibus_target = target;
    }

    /// Override the silence timeout for the next recording session only.
    /// Resets to the configured default after `run_blocking()` completes.
    /// Pass 0 to disable.
    pub fn set_silence_timeout_override(&mut self, seconds: u32) {
        self.silence_timeout_override = Some(seconds);
    }

    /// Initialize the pipeline (load models)
    pub fn initialize(&mut self) -> Result<(), String> {
        info!("Initializing dictation pipeline...");
        info!("STT model repo: {}", self.config.stt_model_repo);

        if self.config.output_method == OutputMethod::Clipboard {
            yammer_output::prepare_paste();
        }

        // Load Kyutai STT model (auto-selects CUDA if available)
        let t0 = Instant::now();
        match KyutaiTranscriber::new(&self.config.stt_model_repo) {
            Ok(transcriber) => {
                self.transcriber = Some(transcriber);
                info!("STT model loaded in {:.2}s", t0.elapsed().as_secs_f64());
            }
            Err(e) => {
                let err = format!("Failed to load STT model: {}", e);
                error!("{}", err);
                return Err(err);
            }
        }

        // Load LLM model if configured
        if self.config.use_llm_correction {
            if let Some(ref llm_path) = self.config.llm_model_path {
                if !llm_path.exists() {
                    warn!("LLM model not found: {:?}, correction disabled", llm_path);
                } else {
                    info!("Loading LLM model from {:?}...", llm_path);
                    let t0 = Instant::now();
                    match Corrector::new(llm_path) {
                        Ok(corrector) => {
                            self.corrector = Some(Arc::new(corrector));
                            info!("LLM model loaded in {:.2}s", t0.elapsed().as_secs_f64());
                        }
                        Err(e) => {
                            let err = format!("Failed to load LLM model: {}", e);
                            error!("{}", err);
                            return Err(err);
                        }
                    }
                }
            }
        } else {
            info!("LLM correction disabled");
        }

        // Pre-initialize audio capture to reduce keypress-to-listening latency
        info!("Pre-initializing audio capture...");
        let capture = if let Some(ref device_name) = self.config.audio_device {
            info!("Using configured audio device: {}", device_name);
            match AudioCapture::with_device(device_name) {
                Ok(c) => {
                    info!(
                        "Audio capture initialized: {} Hz, {} channels",
                        c.sample_rate(),
                        c.channels()
                    );
                    Some(c)
                }
                Err(e) => {
                    warn!("Failed to initialize audio device '{}': {}", device_name, e);
                    warn!("Audio capture will be initialized on first use");
                    None
                }
            }
        } else {
            info!("Using default audio device");
            match AudioCapture::new() {
                Ok(c) => {
                    info!(
                        "Audio capture initialized: {} Hz, {} channels",
                        c.sample_rate(),
                        c.channels()
                    );
                    Some(c)
                }
                Err(e) => {
                    warn!("Failed to initialize default audio: {}", e);
                    warn!("Audio capture will be initialized on first use");
                    None
                }
            }
        };
        self.audio_capture = capture;

        info!("Pipeline initialization complete");
        Ok(())
    }

    /// Check if pipeline is initialized
    pub fn is_initialized(&self) -> bool {
        self.transcriber.is_some()
    }

    /// Get a handle to the cancel flag
    pub fn get_cancel_handle(&self) -> Arc<AtomicBool> {
        self.is_cancelled.clone()
    }

    /// Get a handle to the discard flag
    pub fn get_discard_handle(&self) -> Arc<AtomicBool> {
        self.is_discarded.clone()
    }

    /// Get a handle to the submit flag
    pub fn get_submit_handle(&self) -> Arc<AtomicBool> {
        self.is_submitted.clone()
    }

    fn send_state(&self, state: PipelineState) {
        debug!("Pipeline state: {:?}", state);
        let _ = self.event_tx.try_send(PipelineEvent::StateChanged(state));
    }

    fn send_audio_level(&self, level: f32) {
        let _ = self.event_tx.try_send(PipelineEvent::AudioLevel(level));
    }

    fn send_transcript(&self, text: String, is_partial: bool) {
        let _ = self.event_tx.try_send(PipelineEvent::Transcript { text, is_partial });
    }

    fn send_error(&self, error: String) {
        error!("Pipeline error: {}", error);
        let _ = self.event_tx.try_send(PipelineEvent::Error(error));
    }

    fn reset_cancel(&self) {
        self.is_cancelled.store(false, Ordering::SeqCst);
        self.is_discarded.store(false, Ordering::SeqCst);
        self.is_submitted.store(false, Ordering::SeqCst);
    }

    fn is_cancelled(&self) -> bool {
        self.is_cancelled.load(Ordering::SeqCst)
    }

    fn is_discarded(&self) -> bool {
        self.is_discarded.load(Ordering::SeqCst)
    }

    fn is_submitted(&self) -> bool {
        self.is_submitted.load(Ordering::SeqCst)
    }

    fn create_audio_capture(&self) -> Result<AudioCapture, String> {
        if let Some(ref device_name) = self.config.audio_device {
            info!("Using configured audio device: {}", device_name);
            AudioCapture::with_device(device_name).map_err(|e| {
                let err = format!("Failed to initialize audio device '{}': {}", device_name, e);
                error!("{}", err);
                err
            })
        } else {
            info!("Using default audio device");
            AudioCapture::new().map_err(|e| {
                let err = format!("Failed to initialize audio: {}", e);
                error!("{}", err);
                err
            })
        }
    }

    fn try_start_capture<'a>(
        &self,
        capture: &'a Option<AudioCapture>,
    ) -> Result<
        (
            &'a AudioCapture,
            u32,
            yammer_audio::CaptureHandle,
            mpsc::Receiver<Vec<f32>>,
        ),
        String,
    > {
        let c = capture
            .as_ref()
            .ok_or_else(|| "No pre-initialized capture".to_string())?;
        let sr = c.sample_rate();
        debug!("Using pre-initialized audio capture: {} Hz", sr);
        let (h, r) = c
            .start_capture(50)
            .map_err(|e| format!("Failed to start pre-initialized capture: {}", e))?;
        Ok((c, sr, h, r))
    }

    /// Run the complete dictation pipeline (blocking).
    /// Should be called from spawn_blocking.
    pub fn run_blocking(&mut self) -> Result<String, String> {
        let requested_at = self.requested_at.take().unwrap_or_else(Instant::now);
        let mut timing = StageTimings::new(requested_at);
        let result = self.run_stages(&mut timing);
        let outcome = match &result {
            Ok(_) => "done",
            Err(e) => e.as_str(),
        };
        info!("Dictation timing ({}): {}", outcome, timing.summary(Instant::now()));
        result
    }

    fn run_stages(&mut self, timing: &mut StageTimings) -> Result<String, String> {
        info!("Starting dictation pipeline...");
        self.reset_cancel();

        if !self.is_initialized() {
            let err = "Pipeline not initialized".to_string();
            self.send_error(err.clone());
            self.send_state(PipelineState::Error);
            return Err(err);
        }

        // 1. Listen + transcribe concurrently (Kyutai streams words as user speaks)
        let text = match self.listen_and_transcribe_blocking(timing) {
            Ok(t) => t,
            Err(e) => {
                if e == "No audio recorded" || e == "Discarded" {
                    self.send_state(PipelineState::Discarded);
                } else {
                    self.send_error(e.clone());
                    self.send_state(PipelineState::Error);
                }
                return Err(e);
            }
        };

        // 2. Correct (optional LLM pass)
        let correction_start = Instant::now();
        let correction = self.correct_blocking(&text);
        if self.config.use_llm_correction && self.corrector.is_some() {
            timing.record("correction", correction_start.elapsed());
        }
        let corrected = match correction {
            Ok(t) => t,
            Err(e) if e == "Cancelled" => {
                if self.is_discarded() {
                    self.send_state(PipelineState::Discarded);
                    return Err("Discarded".to_string());
                }
                self.timed_output(&text, timing)?;
                return Ok(text);
            }
            Err(e) => {
                warn!("Correction failed, outputting uncorrected: {}", e);
                self.timed_output(&text, timing)?;
                return Ok(text);
            }
        };

        if self.is_discarded() {
            self.send_state(PipelineState::Discarded);
            return Err("Discarded".to_string());
        }

        // 3. Output text
        match self.timed_output(&corrected, timing) {
            Ok(()) => Ok(corrected),
            Err(e) => {
                self.send_error(e.clone());
                self.send_state(PipelineState::Error);
                Err(e)
            }
        }
    }

    fn timed_output(&self, text: &str, timing: &mut StageTimings) -> Result<(), String> {
        let start = Instant::now();
        let result = self.output_blocking(text);
        timing.record("typing", start.elapsed());
        result
    }

    /// Listen and transcribe concurrently.
    ///
    /// Audio is captured in chunks, resampled to 24 kHz, fed to Kyutai in
    /// 1920-sample (80 ms) steps, and words are emitted to the UI as they
    /// are recognised — while the user is still speaking.
    fn listen_and_transcribe_blocking(
        &mut self,
        timing: &mut StageTimings,
    ) -> Result<String, String> {
        self.send_state(PipelineState::Listening);
        info!("Starting audio capture + streaming transcription...");

        // Set up audio capture
        let fallback_capture: Option<AudioCapture>;
        let (capture, input_sample_rate, capture_handle, rx) =
            match self.try_start_capture(&self.audio_capture) {
                Ok((c, sr, h, r)) => (c, sr, h, r),
                Err(pre_init_err) => {
                    warn!(
                        "Pre-initialized capture failed: {}, attempting fresh initialization",
                        pre_init_err
                    );
                    fallback_capture = Some(self.create_audio_capture()?);
                    let c = fallback_capture.as_ref().unwrap();
                    let sr = c.sample_rate();
                    match c.start_capture(50) {
                        Ok((h, r)) => (c, sr, h, r),
                        Err(e) => {
                            let err = format!("Failed to start capture: {}", e);
                            error!("{}", err);
                            return Err(err);
                        }
                    }
                }
            };

        let _ = capture;
        info!("Audio capture ready: {} Hz", input_sample_rate);
        let listening_at = Instant::now();
        timing.record_span("keypress_to_listening", timing.started(), listening_at);
        let mut rx = rx;

        // VAD for audio level + speech detection
        let mut vad = VadProcessor::with_threshold(self.config.vad_threshold as f32);
        let mut silent_input = SilentInputDetector::new(input_sample_rate, 1.0);

        // Silence timeout tracking (one-shot override consumed here)
        let silence_seconds = self.silence_timeout_override.take()
            .unwrap_or(self.config.silence_timeout_seconds);
        let silence_timeout = if silence_seconds > 0 {
            Some(std::time::Duration::from_secs(silence_seconds as u64))
        } else {
            None
        };
        let recording_start = Instant::now();

        // Persistent resampler: reuse across chunks to maintain filter continuity
        // and avoid zero-padding artifacts at every chunk boundary.
        let needs_resample = input_sample_rate != KYUTAI_SAMPLE_RATE;
        let mut resampler = if needs_resample {
            Some(AudioResampler::new(input_sample_rate, KYUTAI_SAMPLE_RATE)
                .map_err(|e| format!("Failed to create resampler: {}", e))?)
        } else {
            None
        };
        // Raw input carry buffer: accumulates device-rate samples between chunks
        // so we only feed complete resampler frames (no zero-padding mid-stream)
        let mut raw_carry: Vec<f32> = Vec::new();

        // Carry buffer: accumulates resampled 24 kHz samples between chunks
        let mut carry_buf: Vec<f32> = Vec::with_capacity(KYUTAI_CHUNK_SAMPLES * 4);

        // Reset transcriber state to prevent leakage from prior session
        if let Some(ref mut t) = self.transcriber {
            if let Err(e) = t.reset() {
                warn!("Failed to reset transcriber state: {}", e);
            }
        }

        // Accumulated token IDs from STT (decoded as a batch for correct spacing)
        let mut accumulated_tokens: Vec<u32> = Vec::new();

        // Stamped when a chunk is processed, not captured, so a backlog behind
        // a slow STT step shifts it later.
        let mut last_speech_at: Option<Instant> = None;
        let mut stopped_at: Option<Instant> = None;

        while let Some(chunk) = rx.blocking_recv() {
            // Check discard/cancel before doing any work
            if self.is_discarded() {
                info!("Recording discarded during listen+transcribe");
                return Err("Discarded".to_string());
            }

            if self.is_cancelled() {
                stopped_at = Some(Instant::now());
                info!(
                    "Listening stopped by user, draining remaining audio ({} tokens so far)",
                    accumulated_tokens.len()
                );
                // Flush partial chunk from capture buffer before draining
                capture_handle.flush();
                // Drain any buffered audio chunks so we don't lose the last word
                while let Ok(chunk) = rx.try_recv() {
                    Self::resample_chunk(&chunk, &mut resampler, &mut raw_carry, &mut carry_buf)
                        .map_err(|e| format!("Resampling failed: {}", e))?;
                    while carry_buf.len() >= KYUTAI_CHUNK_SAMPLES {
                        let slice: Vec<f32> = carry_buf.drain(..KYUTAI_CHUNK_SAMPLES).collect();
                        if let Some(ref mut t) = self.transcriber {
                            if let Ok(tokens) = t.step(&slice) {
                                accumulated_tokens.extend(tokens);
                            }
                        }
                    }
                }
                // Flush remaining raw carry through resampler, then flush carry_buf
                Self::flush_resampler(&mut resampler, &mut raw_carry, &mut carry_buf);
                if let Some(ref mut t) = self.transcriber {
                    Self::flush_carry_buf(t, &mut carry_buf, &mut accumulated_tokens);

                    // Feed ~1 second of silence to push the model to emit any
                    // pending word that hasn't been followed by a boundary token.
                    let silence = vec![0.0f32; KYUTAI_CHUNK_SAMPLES];
                    let num_silence_chunks = 13; // ~1.04s at 80ms per chunk
                    for _ in 0..num_silence_chunks {
                        if let Ok(tokens) = t.step(&silence) {
                            accumulated_tokens.extend(tokens);
                        }
                    }
                }
                break;
            }

            // Audio level for the waveform visualisation (on raw device-rate samples)
            let rms = Vad::calculate_rms(&chunk);
            self.send_audio_level(rms);

            if silent_input.feed(&chunk) {
                warn!("Input is pure digital silence; microphone is muted");
                return Err(MIC_MUTED.to_string());
            }

            // VAD for speech detection (used for waveform UI, not timeout gating)
            let _events = vad.process(&chunk);
            if vad.is_speech() {
                last_speech_at = Some(Instant::now());
            }

            // Silence timeout: discard if no tokens transcribed within the timeout.
            // Uses STT output (not VAD) so it won't misfire when the mic is active
            // but VAD thresholds don't trigger. Once any token is transcribed, the
            // timeout is permanently disabled for this session.
            if accumulated_tokens.is_empty() {
                if let Some(timeout) = silence_timeout {
                    if recording_start.elapsed() >= timeout {
                        info!("Silence timeout with no tokens transcribed, discarding");
                        return Err("No audio recorded".to_string());
                    }
                }
            }

            // Resample to 24 kHz using persistent resampler (no zero-padding mid-stream)
            Self::resample_chunk(&chunk, &mut resampler, &mut raw_carry, &mut carry_buf)
                .map_err(|e| format!("Resampling failed: {}", e))?;

            // Drain carry buffer in 1920-sample steps
            while carry_buf.len() >= KYUTAI_CHUNK_SAMPLES {
                let slice: Vec<f32> = carry_buf.drain(..KYUTAI_CHUNK_SAMPLES).collect();

                let t = self.transcriber.as_mut().unwrap();
                let new_tokens = t.step(&slice)
                    .map_err(|e| format!("STT step failed: {}", e))?;

                if !new_tokens.is_empty() {
                    accumulated_tokens.extend(&new_tokens);
                    let partial_text = t.decode_tokens(&accumulated_tokens);
                    debug!("Partial transcript: {:?}", partial_text);
                    self.send_transcript(partial_text, true);
                }
            }

            // Safety max-duration timeout
            let max_seconds = self.config.max_recording_seconds;
            if max_seconds > 0 {
                let elapsed = recording_start.elapsed().as_secs() as u32;
                if elapsed >= max_seconds {
                    warn!("Recording timeout ({}s max)", max_seconds);
                    stopped_at = Some(Instant::now());
                    Self::flush_resampler(&mut resampler, &mut raw_carry, &mut carry_buf);
                    if let Some(ref mut t) = self.transcriber {
                        Self::flush_carry_buf(t, &mut carry_buf, &mut accumulated_tokens);
                    }
                    break;
                }
            }
        }

        let final_text = self.transcriber.as_ref().unwrap()
            .decode_tokens(&accumulated_tokens);

        let transcript_at = Instant::now();
        let stopped_at = stopped_at.unwrap_or(transcript_at);
        timing.record_span("listening", listening_at, stopped_at);
        // VAD can miss quiet speech entirely; fall back to the stop.
        timing.record_span(
            "speech_to_transcript",
            last_speech_at.unwrap_or(stopped_at),
            transcript_at,
        );
        timing.record_span("stop_to_transcript", stopped_at, transcript_at);

        if final_text.trim().is_empty() {
            warn!("No speech recognised");
            return Err("No audio recorded".to_string());
        }

        info!("Transcription complete: {:?}", final_text);
        // Send final transcript (partial=true if LLM correction will follow)
        self.send_transcript(final_text.clone(), self.corrector.is_some());

        Ok(final_text)
    }

    /// Resample a chunk of device-rate audio into the 24 kHz carry buffer.
    ///
    /// Uses a persistent resampler (if resampling is needed) and a raw input
    /// carry buffer so that only complete resampler frames are processed — no
    /// zero-padding artifacts mid-stream.
    fn resample_chunk(
        chunk: &[f32],
        resampler: &mut Option<AudioResampler>,
        raw_carry: &mut Vec<f32>,
        carry_buf: &mut Vec<f32>,
    ) -> Result<(), String> {
        match resampler {
            Some(ref mut r) => {
                raw_carry.extend_from_slice(chunk);
                let frame_size = r.input_frames_next();
                while raw_carry.len() >= frame_size {
                    let frame: Vec<f32> = raw_carry.drain(..frame_size).collect();
                    let resampled = r.resample(&frame)
                        .map_err(|e| format!("Resampling failed: {}", e))?;
                    carry_buf.extend_from_slice(&resampled);
                }
                Ok(())
            }
            None => {
                // No resampling needed — input is already at 24 kHz
                carry_buf.extend_from_slice(chunk);
                Ok(())
            }
        }
    }

    /// Flush remaining raw samples through the resampler (zero-padded to a
    /// complete frame). Only called at end-of-recording.
    fn flush_resampler(
        resampler: &mut Option<AudioResampler>,
        raw_carry: &mut Vec<f32>,
        carry_buf: &mut Vec<f32>,
    ) {
        if let Some(ref mut r) = resampler {
            if !raw_carry.is_empty() {
                let frame_size = r.input_frames_next();
                raw_carry.resize(frame_size, 0.0);
                if let Ok(resampled) = r.resample(raw_carry) {
                    carry_buf.extend_from_slice(&resampled);
                }
                raw_carry.clear();
            }
        }
    }

    /// Pad the carry buffer with zeros and run one final step to flush any
    /// partial word the model is accumulating.
    fn flush_carry_buf(
        transcriber: &mut KyutaiTranscriber,
        carry_buf: &mut Vec<f32>,
        accumulated_tokens: &mut Vec<u32>,
    ) {
        if carry_buf.is_empty() {
            return;
        }
        // Pad to a full chunk
        carry_buf.resize(KYUTAI_CHUNK_SAMPLES, 0.0);
        if let Ok(tokens) = transcriber.step(carry_buf) {
            accumulated_tokens.extend(tokens);
        }
        carry_buf.clear();
    }

    /// Correct text using LLM (blocking)
    fn correct_blocking(&self, text: &str) -> Result<String, String> {
        if !self.config.use_llm_correction || self.corrector.is_none() {
            return Ok(text.to_string());
        }

        self.send_state(PipelineState::Correcting);

        if self.is_cancelled() {
            return Err("Cancelled".to_string());
        }

        let corrector = self.corrector.as_ref().unwrap();

        info!("Correcting text: {:?}", text);

        let start = Instant::now();

        let result = match corrector.correct(text) {
            Ok(r) => r,
            Err(e) => {
                let err = format!("Correction failed: {}", e);
                error!("{}", err);
                return Err(err);
            }
        };

        info!(
            "Correction complete in {:.2}s: {:?}",
            start.elapsed().as_secs_f32(),
            result.text
        );

        self.send_transcript(result.text.clone(), false);

        Ok(result.text)
    }

    /// Output text (blocking)
    fn output_blocking(&self, text: &str) -> Result<(), String> {
        if text.trim().is_empty() {
            warn!("Empty text, nothing to output");
            self.send_state(PipelineState::Done);
            return Ok(());
        }

        let submit = self.is_submitted();
        let text_with_space = output_payload(text, submit);
        info!("Outputting text: {:?} (submit={})", text_with_space, submit);

        if self.release_focus_for_output() {
            info!("Hid window to return focus to the dictation target");
        }

        if let (Some(engine), Some(target)) = (self.ibus_engine.get(), self.ibus_target.as_ref()) {
            match engine.commit_text(target, &text_with_space) {
                Ok(()) => {
                    info!("Text output successful (ibus)");
                    if submit {
                        press_enter();
                    }
                    self.send_state(PipelineState::Done);
                    return Ok(());
                }
                Err(e) => {
                    warn!("ibus commit_text failed, falling back to xdotool/xclip: {}", e);
                }
            }
        }

        let output = TextOutput::with_options(
            self.config.output_method,
            self.config.typing_delay_ms,
        )
        .with_target_window(self.target_window.clone());

        match output.output(&text_with_space) {
            Ok(()) => {
                info!("Text output successful (xdotool/xclip fallback)");
                if submit {
                    press_enter();
                }
            }
            Err(e) => {
                let err = format!("Output failed: {}", e);
                error!("{}", err);
                return Err(err);
            }
        }

        self.send_state(PipelineState::Done);
        Ok(())
    }
}

/// Text as sent to the target. Plain output gets a trailing space so
/// consecutive dictations don't squish words; a submitted message is sent as
/// spoken, since the Enter after it ends the line.
fn output_payload(text: &str, submit: bool) -> String {
    if submit {
        text.to_string()
    } else {
        format!("{} ", text)
    }
}

/// Press Enter after a submitted dictation. The text is already out, so a
/// failure is logged rather than turned into a dictation error.
fn press_enter() {
    match yammer_output::press_enter() {
        Ok(()) => info!("Pressed Enter to submit"),
        Err(e) => warn!("Failed to press Enter after output: {}", e),
    }
}

// Compile-time assertion that DictationPipeline is Send + Sync.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DictationPipeline>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipeline_state_as_str() {
        assert_eq!(PipelineState::Idle.as_str(), "idle");
        assert_eq!(PipelineState::Listening.as_str(), "listening");
        assert_eq!(PipelineState::Correcting.as_str(), "correcting");
        assert_eq!(PipelineState::Done.as_str(), "done");
        assert_eq!(PipelineState::Error.as_str(), "error");
        assert_eq!(PipelineState::Discarded.as_str(), "discarded");
        assert_eq!(PipelineState::Reloading.as_str(), "reloading");
    }

    #[test]
    fn test_pipeline_config_default() {
        let config = PipelineConfig::default();
        assert_eq!(config.stt_model_repo, "kyutai/stt-1b-en_fr-candle");
        assert!(config.llm_model_path.is_none());
        assert!(!config.use_llm_correction);
        assert_eq!(config.output_method, OutputMethod::Type);
        assert_eq!(config.typing_delay_ms, 0);
        assert!((config.vad_threshold - 0.01).abs() < f64::EPSILON);
        assert!(config.audio_device.is_none());
        assert_eq!(config.silence_timeout_seconds, 5);
    }

    #[test]
    fn release_focus_calls_the_hook_and_reports_whether_it_released() {
        let (tx, _rx) = mpsc::channel(10);
        let mut pipeline = DictationPipeline::new(PipelineConfig::default(), tx);
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = calls.clone();
        pipeline.set_release_focus(Arc::new(move || {
            seen.fetch_add(1, Ordering::SeqCst);
            true
        }));

        let started = Instant::now();
        assert!(pipeline.release_focus_for_output());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // No IBus engine, so nothing to wait for.
        assert!(started.elapsed() < FOCUS_RETURN_TIMEOUT);
    }

    #[test]
    fn release_focus_without_a_hook_releases_nothing() {
        let (tx, _rx) = mpsc::channel(10);
        let pipeline = DictationPipeline::new(PipelineConfig::default(), tx);
        assert!(!pipeline.release_focus_for_output());
    }

    #[test]
    fn test_pipeline_not_initialized() {
        let (tx, _rx) = mpsc::channel(10);
        let pipeline = DictationPipeline::new(PipelineConfig::default(), tx);
        assert!(!pipeline.is_initialized());
    }

    #[test]
    fn test_cancel_handle() {
        let (tx, _rx) = mpsc::channel(10);
        let pipeline = DictationPipeline::new(PipelineConfig::default(), tx);

        let cancel_handle = pipeline.get_cancel_handle();
        assert!(!pipeline.is_cancelled());

        cancel_handle.store(true, Ordering::SeqCst);
        assert!(pipeline.is_cancelled());

        pipeline.reset_cancel();
        assert!(!pipeline.is_cancelled());
    }

    #[test]
    fn test_discard_handle() {
        let (tx, _rx) = mpsc::channel(10);
        let pipeline = DictationPipeline::new(PipelineConfig::default(), tx);

        let discard_handle = pipeline.get_discard_handle();
        assert!(!pipeline.is_discarded());

        discard_handle.store(true, Ordering::SeqCst);
        assert!(pipeline.is_discarded());

        pipeline.reset_cancel();
        assert!(!pipeline.is_discarded());
    }

    #[test]
    fn test_submit_handle() {
        let (tx, _rx) = mpsc::channel(10);
        let pipeline = DictationPipeline::new(PipelineConfig::default(), tx);

        let submit_handle = pipeline.get_submit_handle();
        assert!(!pipeline.is_submitted());

        submit_handle.store(true, Ordering::SeqCst);
        assert!(pipeline.is_submitted());

        pipeline.reset_cancel();
        assert!(!pipeline.is_submitted());
    }

    #[test]
    fn test_output_payload_appends_space_for_plain_output() {
        assert_eq!(output_payload("hello there", false), "hello there ");
    }

    #[test]
    fn test_output_payload_omits_space_when_submitting() {
        assert_eq!(output_payload("hello there", true), "hello there");
    }

    #[test]
    fn test_pipeline_events_sent() {
        let (tx, mut rx) = mpsc::channel(10);
        let pipeline = DictationPipeline::new(PipelineConfig::default(), tx);

        pipeline.send_state(PipelineState::Listening);

        let event = rx.try_recv().expect("Should receive event");
        match event {
            PipelineEvent::StateChanged(state) => {
                assert_eq!(state, PipelineState::Listening);
            }
            _ => panic!("Expected StateChanged event"),
        }
    }

    #[test]
    fn test_pipeline_run_without_initialization() {
        let (tx, mut rx) = mpsc::channel(10);
        let mut pipeline = DictationPipeline::new(PipelineConfig::default(), tx);

        let result = pipeline.run_blocking();
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "Pipeline not initialized");

        let mut found_error_state = false;
        while let Ok(event) = rx.try_recv() {
            if let PipelineEvent::StateChanged(PipelineState::Error) = event {
                found_error_state = true;
            }
        }
        assert!(found_error_state);
    }

    #[test]
    fn test_requested_at_is_consumed_by_run() {
        let (tx, _rx) = mpsc::channel(10);
        let mut pipeline = DictationPipeline::new(PipelineConfig::default(), tx);
        pipeline.set_requested_at(Instant::now());

        let _ = pipeline.run_blocking();
        assert!(pipeline.requested_at.is_none());
    }
}
