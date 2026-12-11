# Models Considered

Every speech or language model evaluated for Yammer, and what was decided. Add a row
whenever one is looked at, including the ones rejected after a quick read. Longer
evaluations get their own ADR in this directory and a link here.

## Speech-to-text

| Model | Considered | Decision | Why | Details |
|-------|-----------|----------|-----|---------|
| whisper.cpp via `whisper-rs` | 2025-12-03 | Adopted, then replaced 2026-02-17 | Batch only: no words until the user stops talking. Its bundled ggml clashed with llama_cpp's when both used CUDA, so the LLM was kept on CPU. | `implementation_research.md` |
| Voxtral Mini 4B Realtime (Mistral) | 2026-02-04 | Rejected, revisit if the ecosystem matures | 16 GB VRAM minimum, and vLLM is the only runtime, which means a Python sidecar instead of an embedded Rust library. Revisited 2026-10-10: Q4_K GGUF (3.1 GB on disk) and audio.cpp's streaming C API now remove both blockers. Still no llama.cpp support. Not yet measured against Kyutai. | [ADR-001](001-voxtral-realtime-evaluation.md) |
| Kyutai `stt-1b-en_fr-candle` | 2026-02-17 | **In use** | Streams words as they are spoken, runs in-process through candle. English and French. Needs CUDA: CPU inference is too slow for live audio. | [plan 001](../../plans/001-kyutai-stt-integration.md) |
| Cohere Transcribe 2.0 Nano | 2026-12-10 | Not yet decided: benchmark against Kyutai first | 450M params, 14 languages, Apache 2.0. Open ASR Leaderboard 9-set average WER 5.77 per the card, and rarely outputs text on silence (0.61% of HushBench clips). Batch only, so as a drop-in replacement it would lose the live transcript, as whisper did. The better fit is a final pass over the buffered audio after Kyutai's live preview, where its `clean` mode might also replace the TinyLlama correction. The only Rust runtime is the third-party `second-state/cohere_transcribe_rs` (libtorch through `tch`, CPU on Linux), which reports 0.24 s for an 8 s clip on an M4 Pro CPU. Not measured on iris. | [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), [`cohere_transcribe_rs`](https://github.com/second-state/cohere_transcribe_rs) |
| Whistle (Cactus Compute) | 2026-10-08 | Rejected | 16.9 MB, CPU only, Apache 2.0, 7 languages, C API. Batch only with a 30 s cap per pass, so the live transcript would be lost and longer dictations need chunking. Its published accuracy is about Whisper base, well short of a 1B model. Only worth reopening if a GPU-free build becomes a goal. | [blog](https://cactuscompute.com/blog/whistle), [`Cactus-Compute/whistle`](https://huggingface.co/Cactus-Compute/whistle) |

## Text correction

| Model | Considered | Decision | Why | Details |
|-------|-----------|----------|-----|---------|
| TinyLlama 1.1B Chat (Q4_K_M GGUF) via `llama_cpp` | 2025-12-04 | **In use** | Replaced earlier models that were incompatible with the llama_cpp version. Small enough to run on CPU next to the STT model. | commit `b66043c` |
