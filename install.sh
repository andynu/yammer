#!/usr/bin/env bash
# Build the Yammer .deb and install it on this machine.
#
# Follows the build in CLAUDE.local.md: the IBus shim .so is built first
# because the deb packages it but yammer-app doesn't depend on it. Only the
# deb bundle is built; the AppImage step fails in linuxdeploy and isn't
# needed here.
#
# Speech recognition runs on ONNX Runtime, whose CUDA provider needs CUDA 13
# and cuDNN 9 at run time. Neither is on the default library path on iris, so
# their directories are baked into the binary here and preloaded at startup;
# without them Yammer transcribes on the CPU. YAMMER_CUDA_LIB_DIR and
# YAMMER_CUDNN_LIB_DIR override both, at build or run time.
#
# BUILD_ONLY=1 builds the deb without installing it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# /bin/rustc (apt) shadows rustup's toolchain on PATH.
export RUSTC="$HOME/.cargo/bin/rustc"
export RUSTDOC="$HOME/.cargo/bin/rustdoc"
export YAMMER_CUDA_LIB_DIR="${YAMMER_CUDA_LIB_DIR:-/scratch/cuda-13.0/lib64}"
export YAMMER_CUDNN_LIB_DIR="${YAMMER_CUDNN_LIB_DIR:-/scratch/cudnn/nvidia/cudnn/lib}"

version="$(sed -n 's/^ *"version": *"\([^"]*\)".*/\1/p' "$ROOT/yammer-app/src-tauri/tauri.conf.json" | head -n1)"
if [ -z "$version" ]; then
    echo "Could not read version from yammer-app/src-tauri/tauri.conf.json" >&2
    exit 1
fi
deb="$ROOT/target/release/bundle/deb/Yammer_${version}_amd64.deb"

echo "==> Building IBus shim"
(cd "$ROOT" && cargo build --release -p yammer-ibus-shim)

echo "==> Building Yammer ${version} deb"
(cd "$ROOT/yammer-app" && npx tauri build --bundles deb)

if [ ! -f "$deb" ]; then
    echo "Expected package not found: $deb" >&2
    exit 1
fi

if [ "${BUILD_ONLY:-}" = 1 ]; then
    echo "==> Built $deb"
    exit 0
fi

echo "==> Installing $deb"
sudo dpkg -i "$deb"
