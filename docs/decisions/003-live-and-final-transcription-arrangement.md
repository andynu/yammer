# ADR-003: Live and Final Transcription Arrangement

- Status: Accepted 2026-12-11, shipped in 0.6.0
- Date: 2026-12-11
- Beads: yam-vy7 (yam-1c5, yam-6va, yam-ai5, yam-ohu, yam-dgd)
- Follows: [ADR-002](002-asr-benchmark-parakeet-cohere.md)

## Question

Which models and arrangement should Yammer use for two jobs:

1. **Live:** words on screen while Andy is talking.
2. **Final:** the text pasted when he stops.

ADR-002 compared final accuracy only. It recommended keeping Kyutai for live and adding
Cohere Nano on CPU for the final text. This ADR measures live behaviour as well, adds the
GPU, and tests the TinyLlama correction step and hotword biasing.

## Method

The harness is in `/scratch/asr-bench`. Only the scripts are kept there; the models are in
`/scratch/models/asr-eval`.

- **Audio:**
  - `voice`: 19 clips of Andy reading dictation-style prompts, 281 words.
  - `test-clean` and `test-other`: 100 LibriSpeech utterances each.
  - That is 219 clips in all, in `eval/live_manifest.tsv`.
- **Word timing ground truth:** Cohere Nano fp32's word timestamps (`live align`), taking
  the end time of each word.
- **Live simulation:** each clip is fed at real-time rate in the model's own chunk size.
  Kyutai uses 80 ms chunks, Nemotron and Parakeet Unified streaming use 560 ms, and
  pseudo-streaming uses a 500 ms tick unless stated. An update becomes visible at
  `max(audio arrival, previous work done) + compute time`, using the measured compute
  time, so a model that falls behind real time shows up as lag.
- **Pseudo-streaming** (offline models used for live):
  - `full` re-decodes the whole buffer on every tick.
  - `phrase` freezes text at pauses (400 ms below a noise floor + 10 dB) and re-decodes only
    the current phrase.
- **Metrics** (`live_score.py`):
  - **first50 / first90:** p50 and p90 of the time from the end of a spoken word to the
    moment the correct word first appears on screen.
  - **churn:** on-screen words later replaced, per final word.
  - **stop:** wait from the end of the audio to the final text.
  - **load:** compute seconds per audio second.
- **Paste formatting** (`format_score.py`): error rate counting case and each punctuation
  mark as tokens, against the prompt sheet. This measures agreement with one reasonable
  formatting, not correctness.
- **Resources:** `/usr/bin/time -v` and per-process `nvidia-smi` sampling (`run.sh`).
- **GPU:** ONNX Runtime 1.31 CUDA provider, with cuDNN 9.29 from the `nvidia-cudnn-cu13`
  wheel unpacked in `/scratch/cudnn`. No system install was needed.
- **Machine:** iris, an RTX A4000. The CPU runs used 4 threads on a Xeon w5-3435X.

## Results

### Final text (offline decode of the whole utterance)

WER after the Whisper normalizer. "Wait" is the time from stop to text.

| Model | voice | test-clean | test-other | wait p50 / p95 | VRAM | formatted ER (voice) |
|-------|------:|-----------:|-----------:|---------------:|-----:|---------------------:|
| Kyutai (streaming, GPU) | 9.42% | 3.27% | 12.29% | 0.115 / 0.116 s | 2666 MB | 25.6% |
| Cohere Nano int8, GPU | 4.35% | 1.84% | 3.55% | 0.113 / 0.197 s | 1880 MB | 14.2% |
| Cohere Nano int8, CPU 4 threads | 4.35% | 1.84% | 3.49% | 0.234 / 0.603 s | 0 (1.3 GB RAM) | 14.2% |
| Parakeet TDT v3, GPU | 5.43% | 1.84% | 3.78% | 0.028 / 0.054 s | 3534 MB | 13.9% |
| Parakeet Unified, offline, GPU | 5.80% | 1.52% | 3.31% | 0.043 / 0.099 s | 3406 MB | 14.2% |
| Nemotron 3.5 streaming, GPU | 7.25% | 2.94% | 7.57% | 0.052 / 0.106 s | 3538 MB | 21.9% |

The GPU does not change WER, apart from rounding in test-other. For a dictation-length
clip, the GPU halves Cohere's p95 wait and brings it level with Kyutai.

### Live: true streaming models (voice set; LibriSpeech within 0.1 s)

| Arrangement | first50 | first90 | churn | stop | load | live WER |
|-------------|--------:|--------:|------:|-----:|-----:|---------:|
| Kyutai, GPU (today) | 0.75 s | 0.90 s | 0.00 | 0.12 s | 0.13 | 9.42% |
| Nemotron 3.5, GPU | 0.50 | 0.77 | 0.13 | 0.07 | 0.04 | 7.25% |
| Nemotron 3.5, CPU | 0.60 | 0.89 | 0.13 | 0.45 | 0.27 | 7.25% |
| Parakeet Unified streaming, GPU | 0.95 | 1.22 | 0.10 | 0.04 | 0.04 | 5.07% |
| Parakeet Unified streaming, CPU | 1.14 | 1.41 | 0.10 | 0.50 | 0.35 | 5.07% |

Churn here is a word extending as more audio arrives ("sum" becoming "summarize"), not a
rewrite of earlier text.

### Live: pseudo-streaming with offline models (voice set)

| Arrangement | first50 | first90 | churn | stop p50 / p95 | load | final WER |
|-------------|--------:|--------:|------:|---------------:|-----:|----------:|
| Cohere, full re-decode, GPU | 0.22 s | 0.50 s | 0.18 | 0.12 / 0.27 s | 0.20 | 4.35% |
| Cohere, phrase freeze, GPU | 0.20 | 0.48 | 0.15 | 0.10 / 0.19 | 0.18 | 5.80% |
| Cohere, phrase freeze, CPU | 0.22 | 0.50 | 0.15 | 0.18 / 0.64 | 0.22 | 5.80% |
| TDT, full re-decode, GPU | 0.14 | 0.52 | 0.58 | 0.03 / 0.06 | 0.05 | 5.43% |
| TDT, full re-decode every 250 ms, GPU | 0.02 | 0.35 | 0.99 | 0.03 / 0.06 | 0.10 | 5.43% |
| TDT, phrase freeze, GPU | 0.19 | 0.59 | 0.46 | 0.02 / 0.04 | 0.04 | 6.88% |

Phrase freeze loses 1.4 to 1.5 WER points if its pieces become the final text, because
each phrase is decoded without its neighbours. This does not matter if the final text comes
from a separate full decode at stop.

The wait for full re-decode grows with utterance length. On the GPU it is 0.11 s for clips
under 10 s and 0.56 s for clips over 20 s. With phrase freeze it stays at 0.10 to 0.12 s.

**Local agreement** shows only words on which two consecutive decodes agree. Re-scoring the
same runs this way removes almost all churn (0.00 to 0.03). But it pushes Cohere's first50
to 0.89 s and TDT's to 0.82 s, which is slower than Kyutai. At 250 ms ticks, TDT recovers
to 0.36 s with 0.11 churn.

### TinyLlama correction (yam-ohu)

This uses the production `yammer-llm` `Corrector`, with its prompt and guard, on the final
transcripts.

| Input | voice | test-clean | test-other | formatted ER (voice) |
|-------|------:|-----------:|-----------:|---------------------:|
| Kyutai | 9.42% → 10.87% | 3.27% → 7.64% | 12.29% → 16.78% | 25.6% → 29.3% |
| Cohere Nano | 4.35% → 8.70% | 1.84% → 8.33% | 3.55% → 8.87% | 14.2% → 22.8% |
| Parakeet TDT | 5.43% → 9.78% | 1.84% → 6.49% | 3.78% → 10.34% | 13.9% → 21.6% |

Correction adds 0.90 s at p50 and 1.6 s at p95 on CPU. It changed 121 of 219 Cohere
transcripts, with these kinds of edits:

- splitting sentences ("the hotel. Demanded a surrender")
- rephrasing ("delighted for seeing" → "delighted to see")
- dropping words
- inventing misspellings ("Spoke the squire" → "Spokepthe squirer")

`yammer.log` already shows `correction=0ms` on Andy's dictations, so correction is off in
practice.

### Hotword biasing (Parakeet and Nemotron only)

The bias list was 40 phrases in `voice/hotwords.txt`, including Gitea, Sidekiq, Solid Queue,
Kyutai, gemstash and the host names. Cohere has no biasing API.

| Model | voice: none / α 1.0 / α 1.5 | test-other: none / α 1.0 / α 1.5 |
|-------|----------------------------:|---------------------------------:|
| TDT | 5.43 / 3.99 / 3.99% | 3.78 / 3.90 / 3.96% |
| Unified offline | 5.80 / 4.35 / 4.35% | 3.31 / 3.37 / 3.66% |
| Unified streaming | 5.07 / 3.62 / 3.99% | 3.55 / 3.61 / 4.26% |
| Nemotron | 7.25 / 7.61 / 8.70% | 7.57 / 7.86 / 8.87% |

Biasing fixed "Sidekiq" and "Kyutai" in one model or the other. "Gitea" still came out as
"Gatilla" and "Katia", "Solid Queue" as "solid cube", and "corradin" as "Cordon".
Biasing gained 1 to 1.5 points on the voice set and cost 0.1 to 0.7 points on the
LibriSpeech sets. On 281 words, one word is 0.36 points.

## Findings

1. **Kyutai has the slowest live preview and the worst text.** Words appear 0.75 s
   after they are spoken. Cohere re-decoding every 500 ms on the GPU shows them in 0.22 s,
   with half the voice-set error rate, and it uses 0.8 GB less VRAM.
2. **One offline model can do both jobs.** Cohere with full re-decode on the GPU gives a
   0.22 s preview and a 4.35% final text from the same model. Its stop wait is 0.12 s,
   the same as Kyutai's today. The cost is churn: about one word in six on screen gets
   rewritten before it settles. Kyutai never rewrites a word.
3. **TDT is faster but flickers.** On the GPU it shows words sooner, at 0.14 s, but more
   than half of them get rewritten.
4. **The true streaming NVIDIA models don't beat pseudo-streaming.** Nemotron is less
   accurate. Unified streaming shows its words later than Kyutai.
5. **The CPU-only arrangement works.** Cohere int8 with phrase freeze on 4 CPU threads
   keeps the 0.22 s preview, but the final wait reaches 0.64 s at p95 and it uses about
   0.9 cores while Andy talks.
6. **TinyLlama correction makes the text worse.** Every model gets worse with it, and it
   adds a second of latency.
7. **Hotwords don't fix the proper nouns.** They give a small, inconsistent gain on
   jargon and leave the worst proper nouns wrong. They are not a reason to choose Parakeet
   over Cohere.
8. **Pasting takes longer than transcribing.** `yammer.log` shows `typing=642ms` on
   every dictation, five times the transcription wait. Filed as yam-q7o.

## Recommendation

Replace Kyutai with Cohere Transcribe 2.0 Nano (int8) for both jobs. Run it on the GPU when
one is available, and fall back to CPU.

- **Live:** pseudo-streaming with phrase freeze, re-decoding the current phrase every
  500 ms. This holds the per-tick cost flat however long Andy talks. With full re-decode,
  cost grows with the length of the buffer: about 0.2 GPU-s per audio second over 10 s
  clips, and 0.56 s waits on 20 s clips. Expected preview lag is 0.20 to 0.22 s at p50
  and under 0.5 s at p90.
- **Final:** at stop, one full decode of the whole utterance, which gets the 4.35% WER
  rather than phrase freeze's 5.80%. Expected wait is 0.11 s at p50 and 0.20 s at p95 on
  the GPU, and 0.23 / 0.60 s on CPU.
- **Correction:** keep TinyLlama off. Remove it from the default path, or leave it as an
  opt-in.
- **Hotwords:** skip for now. If proper nouns become the main complaint, a plain
  find-and-replace list on the final text (Gatilla → Gitea) is cheaper and more
  predictable than acoustic biasing.

This supersedes ADR-002's "Kyutai live plus Cohere final". The live preview gets 3x faster,
VRAM drops from 4.5 GB for both models to 1.9 GB, and one runtime replaces two.

## Caveats

- **Churn is measured, not seen.** Whether 0.15 rewritten words per word reads as
  acceptable flicker needs Andy to watch it. If it doesn't, the fallback is local agreement
  at 250 ms ticks, which roughly doubles the GPU load.
- **The live timings are simulated** from measured per-chunk compute, assuming the GPU has
  nothing else to do. The resident yammer-app and other GPU users were not contending.
- **The ground-truth word times come from Cohere's own aligner,** which slightly favours
  Cohere if its alignment is biased late or early.
- **The voice set is 281 words,** so differences under about 1 point (3 words) are noise.
- **The phrase-freeze pause rule is the harness's, not Yammer's VAD.** Production would
  reuse the existing VAD.
- **Cohere is English-only in this build.** Kyutai also handles French, which nobody has
  asked for.
- **Every Cohere live run used int8.** `parakeet-rs` loads the `*_quantized.onnx` files
  whenever they are present. Only the alignment pass used fp32, from a directory without
  them.
