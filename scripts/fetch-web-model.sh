#!/usr/bin/env sh
# Fetch and convert the checkpoint embedded in the browser build.
#
# `crates/maizou-web` compiles `assets/realesr-general-x4v3.safetensors` into
# the wasm module with `include_bytes!`, but the converted file is not tracked
# in git: it is generated here from the official Real-ESRGAN release instead.
# `npm run wasm` (and therefore `dev`, `build` and `just web`) runs this
# script before invoking wasm-pack.
#
#   scripts/fetch-web-model.sh          # download (once) and convert if needed
#   FORCE=1 scripts/fetch-web-model.sh  # always regenerate
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
NAME=realesr-general-x4v3
URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/$NAME.pth"
# sha256 of the upstream release asset.
PTH_SHA256=8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292

PTH="$ROOT/models/$NAME.pth"
OUT="$ROOT/crates/maizou-web/assets/$NAME.safetensors"

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d' ' -f1
    else
        echo "error: need sha256sum or shasum to verify the checkpoint" >&2
        exit 1
    fi
}

if [ -s "$OUT" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "web model: $OUT is up to date"
    exit 0
fi

mkdir -p "$(dirname -- "$PTH")" "$(dirname -- "$OUT")"

# Keep the PyTorch checkpoint in models/ (git-ignored) so the CLI, the desktop
# UI and later web builds reuse it.
if [ ! -s "$PTH" ] || [ "$(sha256 "$PTH")" != "$PTH_SHA256" ]; then
    echo "web model: downloading $URL"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --retry-delay 2 -o "$PTH.part" "$URL"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$PTH.part" "$URL"
    else
        echo "error: need curl or wget to download the checkpoint" >&2
        exit 1
    fi
    actual=$(sha256 "$PTH.part")
    if [ "$actual" != "$PTH_SHA256" ]; then
        rm -f "$PTH.part"
        echo "error: $PTH has sha256 $actual, expected $PTH_SHA256" >&2
        exit 1
    fi
    mv "$PTH.part" "$PTH"
fi

# The browser cannot read PyTorch zip archives from memory, so the checkpoint
# is converted with the workspace's own converter. No backend features are
# needed: loading and serializing a state dict never touches a device.
echo "web model: converting $PTH -> $OUT"
cargo run --quiet --release --locked -p maizou-cli --no-default-features \
    -- convert "$PTH" "$OUT.part"
mv "$OUT.part" "$OUT"
