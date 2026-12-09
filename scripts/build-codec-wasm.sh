#!/usr/bin/env bash
# Build the lazily-loaded codec modules (currently blosc.wasm) into target/codecs/.
# Usage: scripts/build-codec-wasm.sh            (all inner codecs)
#        CODEC_FEATURES=none scripts/build-codec-wasm.sh   (BloscLZ + LZ4/LZ4HC only)
set -euo pipefail

cd "$(dirname "$0")/.."
FEATURES=${CODEC_FEATURES:-default}
ARGS=(--locked -p rg-codec-blosc-wasm --target wasm32-unknown-unknown --release)
case "$FEATURES" in
  default) ;;
  none) ARGS+=(--no-default-features) ;;
  *) ARGS+=(--no-default-features --features "$FEATURES") ;;
esac
cargo build "${ARGS[@]}"

SRC="target/wasm32-unknown-unknown/release/rg_codec_blosc_wasm.wasm"
OUT="target/codecs/blosc.wasm"
mkdir -p target/codecs
cp "$SRC" "$OUT"
RAW_BEFORE=$(wc -c < "$OUT")
GZ_BEFORE=$(gzip -9nc "$OUT" | wc -c)
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
    --enable-sign-ext --enable-mutable-globals "$OUT" -o "$OUT.opt"
  mv "$OUT.opt" "$OUT"
fi
RAW=$(wc -c < "$OUT")
GZ=$(gzip -9nc "$OUT" | wc -c)
echo "blosc.wasm [$FEATURES]: raw ${RAW_BEFORE} -> ${RAW} bytes | gzip-9 ${GZ_BEFORE} -> ${GZ} bytes"

if [ "$FEATURES" = "none" ]; then
  DEFAULT_MAX_GZ=16384
else
  DEFAULT_MAX_GZ=65536
fi
MAX_GZ=${MAX_BLOSC_WASM_GZIP_BYTES:-$DEFAULT_MAX_GZ}
if [ "$GZ" -gt "$MAX_GZ" ]; then
  echo "error: blosc.wasm [$FEATURES] gzip size ${GZ} exceeds cap ${MAX_GZ} bytes (MAX_BLOSC_WASM_GZIP_BYTES)" >&2
  exit 1
fi
