//! Live preview from an offline model: re-decode the current phrase on a fixed tick.
//!
//! Text before a pause is frozen, so each tick decodes only the phrase in progress and
//! the cost stays flat however long the dictation runs. The preview is for the screen
//! only: the final text comes from one decode of the whole recording, which is more
//! accurate than the frozen phrases joined together (ADR-003).

use anyhow::Result;

/// Analysis frame for pause detection: 50 ms at 16 kHz.
const FRAME: usize = 800;
/// Quiet frames that make a pause: 400 ms.
const PAUSE_FRAMES: usize = 8;
/// A frame is quiet when it is within this many dB of the noise floor.
const MARGIN_DB: f64 = 10.0;
/// Frames needed before the noise floor is trusted: 500 ms.
const MIN_FLOOR_FRAMES: usize = 10;
/// Shorter segments are not decoded.
const MIN_DECODE_SAMPLES: usize = 1_600;

/// Default re-decode interval: 500 ms at 16 kHz.
pub const DEFAULT_TICK_SAMPLES: usize = 8_000;

pub struct LivePreview {
    audio: Vec<f32>,
    tick: usize,
    decoded_to: usize,
    frozen: String,
    frozen_at: usize,
    /// Pause midpoints not yet frozen, as sample indices.
    pending: Vec<usize>,
    frame_db: Vec<f64>,
    quiet_run: usize,
    seen_speech: bool,
}

impl Default for LivePreview {
    fn default() -> Self {
        Self::new(DEFAULT_TICK_SAMPLES)
    }
}

impl LivePreview {
    pub fn new(tick_samples: usize) -> Self {
        Self {
            audio: Vec::new(),
            tick: tick_samples,
            decoded_to: 0,
            frozen: String::new(),
            frozen_at: 0,
            pending: Vec::new(),
            frame_db: Vec::new(),
            quiet_run: 0,
            seen_speech: false,
        }
    }

    /// Append 16 kHz audio.
    pub fn push(&mut self, pcm_16k: &[f32]) {
        let analysed = self.frame_db.len() * FRAME;
        self.audio.extend_from_slice(pcm_16k);
        let mut start = analysed;
        while start + FRAME <= self.audio.len() {
            self.analyse_frame(start);
            start += FRAME;
        }
    }

    /// The whole recording so far.
    pub fn audio(&self) -> &[f32] {
        &self.audio
    }

    /// A tick's worth of audio has arrived since the last update.
    pub fn due(&self) -> bool {
        self.audio.len() >= self.decoded_to + self.tick
    }

    /// Freeze any finished phrases, decode the current one, and return the preview text.
    pub fn update(&mut self, mut decode: impl FnMut(&[f32]) -> Result<String>) -> Result<String> {
        for p in std::mem::take(&mut self.pending) {
            let seg = Self::decode_segment(&mut decode, &self.audio[self.frozen_at..p])?;
            self.frozen = join(&self.frozen, &seg);
            self.frozen_at = p;
        }
        self.decoded_to = self.audio.len();
        let current = Self::decode_segment(&mut decode, &self.audio[self.frozen_at..])?;
        Ok(join(&self.frozen, &current))
    }

    fn decode_segment(decode: &mut impl FnMut(&[f32]) -> Result<String>, seg: &[f32]) -> Result<String> {
        if seg.len() < MIN_DECODE_SAMPLES {
            return Ok(String::new());
        }
        Ok(decode(seg)?.trim().to_string())
    }

    /// The noise floor is the 10th percentile of frame energy so far. A run of quiet
    /// frames after speech ends a phrase when the next loud frame arrives; the phrase is
    /// cut at the middle of the pause.
    fn analyse_frame(&mut self, start: usize) {
        let frame = &self.audio[start..start + FRAME];
        let rms = (frame.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / FRAME as f64).sqrt();
        self.frame_db.push(20.0 * rms.max(1e-9).log10());
        if self.frame_db.len() < MIN_FLOOR_FRAMES {
            return;
        }
        let mut sorted = self.frame_db.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let threshold = sorted[sorted.len() / 10] + MARGIN_DB;
        let i = self.frame_db.len() - 1;
        if self.frame_db[i] > threshold {
            if self.seen_speech && self.quiet_run >= PAUSE_FRAMES {
                self.pending.push((i - self.quiet_run / 2) * FRAME);
            }
            self.quiet_run = 0;
            self.seen_speech = true;
        } else {
            self.quiet_run += 1;
        }
    }
}

fn join(a: &str, b: &str) -> String {
    match (a.is_empty(), b.is_empty()) {
        (true, _) => b.to_string(),
        (_, true) => a.to_string(),
        _ => format!("{a} {b}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: usize = 16_000;

    fn noise(secs: f64) -> Vec<f32> {
        // Low, deterministic background so the floor is not -180 dB.
        (0..(secs * SR as f64) as usize).map(|i| 0.001 * ((i * 7919 % 13) as f32 / 13.0 - 0.5)).collect()
    }

    fn tone(secs: f64) -> Vec<f32> {
        (0..(secs * SR as f64) as usize).map(|i| 0.3 * (i as f32 * 0.07).sin()).collect()
    }

    /// Fake model: names each decoded segment by its length in tenths of a second.
    fn fake(calls: &mut Vec<usize>) -> impl FnMut(&[f32]) -> Result<String> + '_ {
        move |seg: &[f32]| {
            calls.push(seg.len());
            Ok(format!("w{}", seg.len() * 10 / SR))
        }
    }

    #[test]
    fn due_after_each_tick_of_new_audio() {
        let mut lp = LivePreview::new(8_000);
        lp.push(&noise(0.4));
        assert!(!lp.due());
        lp.push(&noise(0.2));
        assert!(lp.due());
        lp.update(|_| Ok(String::new())).unwrap();
        assert!(!lp.due());
    }

    #[test]
    fn a_pause_freezes_the_phrase_before_it() {
        let mut lp = LivePreview::default();
        for part in [noise(0.6), tone(1.0), noise(0.6), tone(1.0)] {
            lp.push(&part);
        }
        let mut calls = Vec::new();
        let text = lp.update(fake(&mut calls)).unwrap();
        // Frozen: start to mid-pause (0.6 + 1.0 + 0.3 = 1.9 s); current: the rest (1.3 s).
        assert_eq!(text, "w19 w13");

        // Later ticks decode only the current phrase.
        lp.push(&tone(0.5));
        calls.clear();
        let text = lp.update(fake(&mut calls)).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(text, "w19 w18");
    }

    #[test]
    fn a_short_gap_is_not_a_pause() {
        let mut lp = LivePreview::default();
        for part in [noise(0.6), tone(1.0), noise(0.2), tone(1.0)] {
            lp.push(&part);
        }
        let mut calls = Vec::new();
        assert_eq!(lp.update(fake(&mut calls)).unwrap(), "w28");
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn audio_too_short_to_decode_shows_nothing() {
        let mut lp = LivePreview::default();
        lp.push(&tone(0.05));
        let mut calls = Vec::new();
        assert_eq!(lp.update(fake(&mut calls)).unwrap(), "");
        assert!(calls.is_empty());
    }

    #[test]
    fn audio_keeps_the_whole_recording() {
        let mut lp = LivePreview::default();
        lp.push(&tone(0.3));
        lp.push(&noise(0.7));
        assert_eq!(lp.audio().len(), SR);
    }
}
