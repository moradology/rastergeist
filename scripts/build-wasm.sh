#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
cargo build -p rg-wasm --target wasm32-unknown-unknown --release

WASM="target/wasm32-unknown-unknown/release/rg_wasm.wasm"
RAW_BEFORE=$(wc -c < "$WASM")
GZ_BEFORE=$(gzip -9nc "$WASM" | wc -c)

if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -O3 \
    --enable-simd \
    --enable-bulk-memory \
    --enable-nontrapping-float-to-int \
    --enable-sign-ext \
    --enable-mutable-globals \
    "$WASM" -o "${WASM}.opt"
  mv "${WASM}.opt" "$WASM"
fi

RAW_AFTER=$(wc -c < "$WASM")
GZ_AFTER=$(gzip -9nc "$WASM" | wc -c)
echo "rg_wasm.wasm: raw ${RAW_BEFORE} -> ${RAW_AFTER} bytes | gzip-9 ${GZ_BEFORE} -> ${GZ_AFTER} bytes"
