#!/usr/bin/env bash
# Footprint report for rg_wasm.wasm: raw/gzip-9 sizes plus twiggy top/dominators.
# Builds with symbols kept (strip=none) so twiggy can attribute bytes.
set -euo pipefail

cd "$(dirname "$0")/.."
for tool in wasm-opt twiggy; do
  command -v "$tool" >/dev/null 2>&1 || { echo "missing tool: $tool (cargo install twiggy; brew install binaryen)" >&2; exit 1; }
done

CARGO_PROFILE_RELEASE_STRIP=none RUSTFLAGS="-C target-feature=+simd128" \
  cargo build -p rg-wasm --target wasm32-unknown-unknown --release \
  --target-dir "${RG_SIZE_TARGET_DIR:-target/wasm-size}"

SRC="${RG_SIZE_TARGET_DIR:-target/wasm-size}/wasm32-unknown-unknown/release/rg_wasm.wasm"
OUT="${SRC%.wasm}.opt.wasm"
wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
  --enable-sign-ext --enable-mutable-globals -g "$SRC" -o "$OUT"

echo "rg_wasm.wasm (opt, with names): raw $(wc -c < "$OUT") bytes | gzip-9 $(gzip -9nc "$OUT" | wc -c) bytes"
echo; echo "== twiggy top -n 30 =="; twiggy top -n 30 "$OUT"
echo; echo "== twiggy dominators -d 4 =="; twiggy dominators -d 4 "$OUT"
