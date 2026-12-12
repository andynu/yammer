# Yammer

Local speech-to-text with LLM correction for Linux. Speak naturally, get polished text typed into any application.

![Yammer UI](docs/screenshot.png)

## Features

- **Voice Activity Detection** - Automatically detects when you start/stop speaking
- **Speech-to-Text** - Local Cohere Transcribe 2.0 Nano model (int8 ONNX), showing words as you speak and a full-accuracy pass when you stop (English)
- **LLM Text Correction** - Fixes homophones and adds punctuation
- **Floating Overlay** - Transparent window with real-time waveform visualization
- **Universal Input** - Types into any application via xdotool
- **100% Local** - No cloud services, all processing on-device
- **GPU Accelerated** - Speech-to-text runs on CUDA through ONNX Runtime, or on the CPU

## Requirements

- Linux with X11 (Wayland not yet supported)
- Optional: an NVIDIA GPU with CUDA 13 and cuDNN 9 libraries. Point `YAMMER_CUDA_LIB_DIR` and `YAMMER_CUDNN_LIB_DIR` at them (at build or run time). Without them the STT model runs on the CPU: live preview still keeps up, and the final text takes about 0.2 to 0.6 s after you stop instead of 0.1 to 0.2 s
- 4GB RAM minimum, 8GB recommended
- ~3GB disk for models

```bash
# Check your session type
echo $XDG_SESSION_TYPE  # Should output: x11
```

## Quick Start

### 1. Install Dependencies

```bash
# Ubuntu/Debian
sudo apt install clang libclang-dev libasound2-dev xdotool libayatana-appindicator3-dev nodejs npm

# Arch Linux
sudo pacman -S clang alsa-lib xdotool libayatana-appindicator nodejs npm

# Fedora
sudo dnf install clang clang-devel alsa-lib-devel xdotool libayatana-appindicator-gtk3-devel nodejs npm
```

### 2. Build

```bash
git clone https://github.com/andynu/yammer.git
cd yammer
cargo build --release
```

First build compiles llama.cpp and downloads ONNX Runtime (with its CUDA provider, about 120MB).

### 3. Download Models

```bash
cargo run --release --bin yammer download-models
```

Downloads the TinyLlama 1.1B correction model (~670MB) to `~/.local/share/yammer/models/`.

The STT model (int8 files from `altunenes/parakeet-rs/cohere-transcribe-2.0-nano`, ~670MB) is not part of this step. It is fetched from Hugging Face the first time Yammer loads it and cached in `~/.cache/huggingface/hub/`.

### 4. Run

```bash
# GUI mode
cd yammer-app && npm install && npm run tauri dev

# CLI mode (for testing)
cargo run --release --bin yammer dictate
```

## Usage

### GUI Mode

The floating overlay shows:
- Microphone status and state indicator
- Real-time waveform visualization
- Transcribed and corrected text

Press the global hotkey (configurable) to start/stop dictation. Text is automatically typed into the focused application.

### CLI Commands

```bash
# Live dictation
yammer dictate

# List audio devices
yammer list-devices

# Record audio
yammer record --duration 5 --output test.wav

# Transcribe a file
yammer transcribe test.wav

# Test voice activity detection
yammer vad-test --duration 30

# Correct text with LLM
yammer correct "your transcribed text here"
```

## Project Structure

```
yammer/
├── yammer-core/     # Shared types, config, model management
├── yammer-audio/    # Audio capture, VAD, resampling
├── yammer-stt/      # Speech-to-text: Cohere Nano via parakeet-rs, live preview
├── yammer-llm/      # LLM text correction
├── yammer-output/   # Text output via xdotool
├── yammer-cli/      # CLI interface
└── yammer-app/      # Tauri desktop app
```

## Architecture

```
Microphone → Audio Capture → VAD → Resampler (16kHz)
                                       ↓
                 Cohere Nano: current phrase every 500ms (preview)
                              whole recording at stop (final) → LLM Correction → xdotool → Active Window
                                       ↓
                               Tauri UI (waveform, status, live text)
```

## Configuration

VAD sensitivity can be adjusted:

```bash
# More sensitive (quiet speech)
yammer dictate --threshold 0.005

# Less sensitive (loud/clear speech only)
yammer dictate --threshold 0.02
```

## Performance

| Component | Time |
|-----------|------|
| STT model load (cached weights) | under 1s, once at startup |
| Live preview, word spoken to word shown (RTX A4000) | ~0.2s median, ~0.5s p90 |
| Final text after you stop (RTX A4000) | ~0.11s median, ~0.2s p95 |
| Final text after you stop (CPU, 4 threads) | ~0.23s median, ~0.6s p95 |
| LLM correction | 100-500ms |
| VAD latency | ~200ms start, ~400ms end |

The live and final figures are from the benchmark in `docs/decisions/003-live-and-final-transcription-arrangement.md`, on one machine. The app logs a per-dictation stage timing breakdown at `info` level for measuring your own.

## Troubleshooting

**Build fails with "stdbool.h not found"**
```bash
sudo apt install clang libclang-dev
```

**"No audio devices found"**
```bash
sudo apt install libasound2-dev
cargo clean && cargo build --release
```

**Window not transparent**
Requires X11 with a compositor (standard on GNOME/KDE).

**Transcription slow**
Use `--release` builds. If the log shows `CUDA unavailable ... falling back to CPU`, the STT model is running on CPU, which cannot keep up with live audio. Check the NVIDIA driver and that the build had the `cuda` feature (on by default).

## Documentation

- [Audio Testing Guide](./AUDIO_TESTING.md)
- [UI Testing Guide](./yammer-app/TESTING.md)
- [Architecture & Onboarding](./docs/ONBOARDING.md)

## License

MIT - See [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for details.

## Credits

- [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) - Speech recognition
- [parakeet-rs](https://github.com/altunenes/parakeet-rs) and [ONNX Runtime](https://onnxruntime.ai/) (via [ort](https://github.com/pykeio/ort)) - ML inference for the STT model
- [llama.cpp](https://github.com/ggerganov/llama.cpp) - LLM inference
- [Tauri](https://tauri.app/) - Desktop app framework
- [cpal](https://github.com/RustAudio/cpal) - Audio I/O
