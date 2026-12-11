# ADR-002: Parakeet, Nemotron and Cohere Nano Against Kyutai

**Status:** Benchmark complete 2026-12-11. Recommended: keep Kyutai for the live preview and
use Cohere Nano int8 for the final text. Not yet built.
**Bead:** yam-019

## Question

Should a newer open model replace Kyutai `stt-1b-en_fr` (in use since 2026-02-17), or join it
as a final pass over the buffered audio? Parakeet was believed to have been tried before, but
no record of it existed, so it was tested from scratch.

## Candidates

All run in-process from Rust through [`parakeet-rs`](https://github.com/altunenes/parakeet-rs)
0.5.0 (ONNX Runtime, CPU, fp32 unless noted). iris has no cuDNN, so ONNX Runtime's CUDA
provider was not available; GPU numbers for these models are unmeasured.

| Model | Mode | Params | Languages | License |
|-------|------|--------|-----------|---------|
| Kyutai `stt-1b-en_fr-candle` (baseline) | Streaming, candle on CUDA | 1B | en, fr | CC-BY-4.0 |
| `nvidia/parakeet-tdt-0.6b-v3` | Offline | 0.6B | 25 | CC-BY-4.0 |
| `moondream/parakeet-ultra` | Offline (TDT fine-tune) | 0.6B | 25 | CC-BY-4.0 |
| `nvidia/parakeet-unified-en-0.6b` | Offline, or streaming (560 ms chunks) | 0.6B | en | NVIDIA Open Model License |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | Streaming (560 ms chunks) | 0.6B | 40 | OpenMDW-1.1 |
| `CohereLabs/cohere-transcribe-2.0-nano` | Offline, fp32 and int8 | 0.45B | 14 | Apache-2.0 |

## Method

- **Audio:** 100 random utterances each from LibriSpeech test-clean and test-other (seed
  20261210), the five `yammer-stt/tests/fixtures` clips, and three 5 s noise probes (digital
  silence, pink noise, brown noise). Everything resampled to 16 kHz mono so every model gets
  identical input.
- **WER:** jiwer after the Whisper English normalizer, as the Open ASR Leaderboard does.
- **Streaming:** audio fed in the model's chunk size. Kyutai is stepped as `pipeline.rs` does
  it: 80 ms steps, then 13 silence steps to flush.
- **Wait after stop:** the whole call for offline models, the flush after the last chunk for
  streaming ones.
- **Resources:** `/usr/bin/time -v` per run (CPU seconds include model load and one warm-up
  clip); GPU memory sampled per process from `nvidia-smi`. Runs were sequential on an idle
  w5-3435X (16 cores) with the resident yammer-app on the GPU.
- Harness, manifest and raw JSONL: `/scratch/asr-bench` on iris.

## Results

| Run | test-clean WER | test-other WER | Wait p50 / p95 (s) | Slowest chunk / budget | CPU s per audio s | Peak RSS | GPU |
|-----|---------------|----------------|--------------------|------------------------|-------------------|----------|-----|
| Kyutai (GPU) | 3.27% | 12.29% | 0.115 / 0.116 | 0.011 / 0.080 s | 0.13 | 2.2 GB | 2666 MiB |
| Parakeet TDT v3, 4 threads | 1.89% | 3.78% | 0.24 / 0.63 | offline | 0.15 | 3.1 GB | 0 |
| Parakeet Ultra, 4 threads | 1.93% | 3.66% | 0.25 / 0.63 | offline | 0.15 | 3.1 GB | 0 |
| Unified en, offline, 4 threads | 1.52% | 3.31% | 0.28 / 0.71 | offline | 0.16 | 3.1 GB | 0 |
| Cohere Nano fp32, 4 threads | 1.84% | 3.55% | 0.30 / 0.75 | offline | 0.18 | 2.3 GB | 0 |
| Cohere Nano int8, 4 threads | 1.84% | 3.49% | 0.23 / 0.60 | offline | 0.13 | 1.3 GB | 0 |
| Cohere Nano int8, 2 threads | 1.84% | 3.49% | 0.36 / 0.95 | offline | 0.12 | 1.3 GB | 0 |
| Nemotron 3.5 streaming, 4 threads | 2.94% | 7.57% | 0.34 / 0.35 | 0.133 / 0.560 s | 0.89 | 2.6 GB | 0 |
| Unified en, streaming, 4 threads | 1.89% | 3.55% | 0.39 / 0.51 | 0.295 / 0.560 s | 1.22 | 2.9 GB | 0 |
| Unified en, streaming, 2 threads | 1.89% | 3.55% | 0.66 / 0.84 | 0.465 / 0.560 s | 1.15 | 2.9 GB | 0 |

WER does not change with thread count; the 2-thread rows for TDT, Ultra, unified offline and
Nemotron are in the raw results. No model produced text on any of the three noise probes.
Cohere's `clean` mode matched `verbatim` on LibriSpeech, which has no fillers to drop.

Offline wait grows with clip length, about 45 ms per second of audio at 4 threads (median,
Cohere int8): 0.16 s under 5 s, 0.30 s at 5 to 10 s, 0.52 s at 10 to 20 s, 0.89 s at 20 to 40 s.
Kyutai and Nemotron stay flat regardless of length.

### Andy's voice

19 clips, 281 words, read from a prompt sheet of dictation-style lines (commands to Claude
Code, Rails and project vocabulary, names, numbers, one line full of fillers), recorded
2026-12-11 through the default PipeWire source, the Logitech USB mic Yammer uses. One
continuous recording was split at pauses. One fumbled line was dropped. Where all three
offline models agreed on a small departure from the prompt (an added "the", a dropped
"an"), the reference was changed to match. Proper nouns were left as written.

| Run | Voice WER | Wait p50 / p95 (s) | CPU s per audio s | Peak RSS | GPU |
|-----|-----------|--------------------|-------------------|----------|-----|
| Kyutai (GPU) | 9.42% | 0.113 / 0.114 | 0.14 | 2.2 GB | 2666 MiB |
| Cohere Nano int8, 4 threads | 4.35% | 0.26 / 0.36 | 0.13 | 1.0 GB | 0 |
| Cohere Nano int8 `clean`, 4 threads | 4.35% | 0.25 / 0.34 | 0.13 | 1.0 GB | 0 |
| Parakeet TDT v3, 4 threads | 5.43% | 0.27 / 0.37 | 0.18 | 2.8 GB | 0 |
| Unified en, offline, 4 threads | 5.80% | 0.30 / 0.41 | 0.19 | 2.8 GB | 0 |
| Unified en, streaming, 4 threads | 5.07% | 0.49 / 0.52 | 1.18 | 2.8 GB | 0 |
| Nemotron 3.5 streaming, 4 threads | 7.25% | 0.34 / 0.35 | 0.97 | 2.6 GB | 0 |

At 281 words one error is 0.36 points, so Kyutai's gap (about 26 errors against Cohere's
12) is real, and the gaps among Cohere, TDT and unified are not. Every model missed the
same proper nouns: Gitea ("Katia and"), Sidekiq, Solid Queue, Kyutai, corradin. Kyutai's
extra errors were ordinary words: "catholate" for calculate, "strike report" for Stripe,
"bad threshold" for VAD, "Arab message" for error message, "rose" for rows, "safe changes".
Kyutai also turned mid-sentence pauses into sentence breaks ("adds re-ID column. To the wind
table."), which Cohere did not.

## Findings

- Kyutai is the least accurate model tested on harder speech: 12.29% on test-other against
  3.3 to 3.8% for every offline candidate and the unified streaming mode. That gap is far
  outside noise. On test-clean the spread is smaller (3.27% against 1.5 to 1.9%).
- The offline candidates are indistinguishable on accuracy at this sample size (100
  utterances per split; gaps under about 1 point are noise).
- Kyutai's wait after stop (0.115 s) is better than any CPU candidate, and stays flat.
  An offline final pass costs 0.16 to 0.9 s more depending on clip length.
- Cohere Nano int8 has the smallest footprint of the accurate models: 1.3 GB RSS, no GPU,
  0.12 to 0.13 CPU seconds per audio second, and full punctuation and casing. It was the only
  model to get the Apollo 11 line right; the line is famous enough that this may be
  memorization.
- Of the streaming models, the unified model keeps offline-level accuracy, but its slowest
  chunk uses 53% of the 560 ms budget at 4 threads (83% at 2), and it costs about 1.2 cores
  continuously while you speak, roughly 9x Kyutai's CPU. Nemotron 3.5 is cheaper per chunk
  (24%) but only beats Kyutai by about 40% relative on test-other and still costs 0.9 cores.

## Caveats

- LibriSpeech is read audiobook speech. NVIDIA's and Cohere's training sets include the
  LibriSpeech training split, which favors them on this test set. The voice set decides.
- CPU seconds per audio second include model load and a warm-up clip.
- Not measured: these models on GPU (needs cuDNN for ONNX Runtime, or parakeet-rs's
  `burn-cuda` backend), the size ONNX Runtime adds to the deb, and int8 builds of the NVIDIA
  models.

## Recommendation

Against the rubric recorded on yam-019:

- **Kyutai live, Cohere Nano int8 for the final text.** It cuts voice-set WER by 54%
  relative (gate: 15%). It adds 0.24 s at p95 on dictation-length clips (gate: 0.5 s); on
  LibriSpeech's longer clips the p95 increase is 0.49 s. Cohere itself takes 1.0 GB RAM, no
  GPU and 0.13 CPU seconds per audio second. Recommended. Whether its punctuated, cased
  output makes the TinyLlama correction stage unnecessary is not yet measured.
- **Cohere alone, with no live preview,** would also free Kyutai's 2.6 GB of GPU memory and
  remove the patched CUDA build, at the cost of the live transcript.
- **Replace Kyutai with a streaming model:** neither streaming candidate passes cleanly.
  Unified streaming misses the 50% chunk-budget gate by 3 points and costs about 1.2 cores
  while you speak. Nemotron 3.5 passes the chunk gate but its wait after stop (0.34 s) is
  worse than Kyutai's. Both go to Andy as trade-offs, not recommendations.
