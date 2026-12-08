#!/usr/bin/env bash
# Build the Yammer .deb and install it on this machine.
#
# Follows the build in CLAUDE.local.md: the IBus shim .so is built first
# because the deb packages it but yammer-app doesn't depend on it, and the
# CUDA 13.0 toolkit in /scratch is used because the system CUDA 12.5 headers
# don't compile against this glibc. Only the deb bundle is built; the
# AppImage step fails in linuxdeploy and isn't needed here.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA="${CUDA:-/scratch/cuda-13.0}"

# /bin/rustc (apt) shadows rustup's toolchain on PATH.
export RUSTC="$HOME/.cargo/bin/rustc"
export RUSTDOC="$HOME/.cargo/bin/rustdoc"
export PATH="$CUDA/bin:$PATH"
export CUDA_ROOT="$CUDA" CUDA_PATH="$CUDA" CUDA_HOME="$CUDA"
export RUSTFLAGS="-C link-arg=-Wl,-rpath,$CUDA/lib64"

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

echo "==> Installing $deb"
sudo dpkg -i "$deb"
