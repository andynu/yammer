# Models Considered

Every speech or language model evaluated for Yammer, and what was decided. Add a row
whenever one is looked at, including the ones rejected after a quick read. Longer
evaluations get their own ADR in this directory and a link here.

## Speech-to-text

| Model | Considered | Decision | Why | Details |
|-------|-----------|----------|-----|---------|
| whisper.cpp via `whisper-rs` | 2025-12-03 | Adopted, then replaced 2026-02-17 | Batch only: no words until the user stops talking. Its bundled ggml clashed with llama_cpp's when both used CUDA, so the LLM was kept on CPU. | `implementation_research.md` |
| Voxtral Mini 4B Realtime (Mistral) | 2026-02-04 | Rejected, revisit if the ecosystem matures | 16 GB VRAM minimum, and vLLM is the only runtime, which means a Python sidecar instead of an embedded Rust library. Revisited 2026-10-10: Q4_K GGUF (3.1 GB on disk) and audio.cpp's streaming C API now remove both blockers. Still no llama.cpp support. Not yet measured against Kyutai. | [ADR-001](001-voxtral-realtime-evaluation.md) |
| Kyutai `stt-1b-en_fr-candle` | 2026-02-17 | **In use**; replacement proposed 2026-12-11 | Streams words as they are spoken, runs in-process through candle. English and French. Needs CUDA: CPU inference is too slow for live audio. Measured 2026-12-11: words appear 0.75 s after they are spoken, against 0.22 s for Cohere Nano re-decoding every 500 ms, and Kyutai's error rate is about twice Cohere's. | [plan 001](../../plans/001-kyutai-stt-integration.md), [ADR-003](003-live-and-final-transcription-arrangement.md) |
| Cohere Transcribe 2.0 Nano | 2026-12-10 | Recommended 2026-12-11 to replace Kyutai for both live and final text; not yet built | Offline only. int8 on CPU via `parakeet-rs`: WER on Andy's voice 4.35% against Kyutai's 9.42%, LibriSpeech test-other 3.49% against 12.29%. 1.0 to 1.3 GB RAM, no GPU, adds about 0.24 s at p95 on dictation-length clips. Punctuated and cased. On the GPU (1.9 GB VRAM): 0.11 s wait. As a live preview, re-decoding the current phrase every 500 ms: 0.22 s word lag, with about one word in six rewritten. No hotword biasing. | [ADR-002](002-asr-benchmark-parakeet-cohere.md), [ADR-003](003-live-and-final-transcription-arrangement.md) |
| Parakeet TDT 0.6B v3 (NVIDIA) | 2026-12-10 | Not chosen; ties Cohere on accuracy with a larger footprint | Offline only. test-other WER 3.78%, 3.1 GB RAM on CPU. No earlier record of a Parakeet trial existed. | [ADR-002](002-asr-benchmark-parakeet-cohere.md) |
| Parakeet Ultra (Moondream TDT fine-tune) | 2026-12-10 | Not chosen; no gain over TDT v3 | test-other WER 3.66%, same speed and size as TDT v3. | [ADR-002](002-asr-benchmark-parakeet-cohere.md) |
| Parakeet Unified en 0.6B (NVIDIA) | 2026-12-10 | Trade-off for Andy: only streaming model at offline-level accuracy | test-other WER 3.31% offline, 3.55% streaming. Streaming costs about 1.2 CPU cores while speaking, and its slowest 560 ms chunk takes 53% of the budget at 4 threads. English only. | [ADR-002](002-asr-benchmark-parakeet-cohere.md) |
| Nemotron 3.5 ASR Streaming 0.6B (NVIDIA) | 2026-12-10 | Not chosen as it stands | Streaming, 40 languages. test-other WER 7.57%, better than Kyutai's 12.29% but well behind the others. Costs 0.9 CPU cores while speaking, and its 0.34 s wait after stop is worse than Kyutai's 0.115 s. | [ADR-002](002-asr-benchmark-parakeet-cohere.md) |
| Whistle (Cactus Compute) | 2026-10-08 | Rejected | 16.9 MB, CPU only, Apache 2.0, 7 languages, C API. Batch only with a 30 s cap per pass, so the live transcript would be lost and longer dictations need chunking. Its published accuracy is about Whisper base, well short of a 1B model. Only worth reopening if a GPU-free build becomes a goal. | [blog](https://cactuscompute.com/blog/whistle), [`Cactus-Compute/whistle`](https://huggingface.co/Cactus-Compute/whistle) |

## Text correction

| Model | Considered | Decision | Why | Details |
|-------|-----------|----------|-----|---------|
| TinyLlama 1.1B Chat (Q4_K_M GGUF) via `llama_cpp` | 2025-12-04 | Configured but off in practice (`correction=0ms` in the log); removal recommended 2026-12-11 | Replaced earlier models that were incompatible with the llama_cpp version. Small enough to run on CPU next to the STT model. Measured 2026-12-11 with the production prompt: it roughly doubles WER on Kyutai, Cohere and Parakeet output (Cohere voice 4.35% → 8.70%) and adds 0.9 s. | commit `b66043c`, [ADR-003](003-live-and-final-transcription-arrangement.md) |
