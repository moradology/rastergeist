#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
# An explicit second argument (even "") is authoritative; RG_WASM_FEATURES applies only to
# ad-hoc builds that pass no feature list.
if (( $# >= 2 )); then FEATURES="$2"; else FEATURES="${RG_WASM_FEATURES:-}"; fi
cargo build --locked -p rg-wasm --target wasm32-unknown-unknown --profile wasm-release ${FEATURES:+--features "$FEATURES"}

WASM="target/wasm32-unknown-unknown/wasm-release/rg_wasm.wasm"
OUT="${1:-target/wasm32-unknown-unknown/release/rg_wasm.wasm}"
mkdir -p "$(dirname "$OUT")"
RAW_BEFORE=$(wc -c < "$WASM")
GZ_BEFORE=$(gzip -9nc "$WASM" | wc -c)

if [[ "${RG_REQUIRE_WASM_OPT:-0}" == 1 ]] && ! command -v wasm-opt >/dev/null 2>&1; then
  echo "error: RG_REQUIRE_WASM_OPT=1 but wasm-opt (Binaryen) is not on PATH" >&2
  exit 1
fi

if command -v wasm-opt >/dev/null 2>&1; then
  # Finish with a size pass after folding and deduplication. Keep wasm-size.sh in sync.
  wasm-opt -O3 --one-caller-inline-max-function-size=192 --merge-similar-functions --code-folding --duplicate-function-elimination \
    -Os --reorder-functions --strip-producers \
    --enable-simd \
    --enable-bulk-memory \
    --enable-nontrapping-float-to-int \
    --enable-sign-ext \
    --enable-mutable-globals \
    "$WASM" -o "${OUT}.opt"
  mv "${OUT}.opt" "$OUT"
elif [[ "$OUT" != "$WASM" ]]; then
  cp "$WASM" "$OUT"
fi

RAW_AFTER=$(wc -c < "$OUT")
GZ_AFTER=$(gzip -9nc "$OUT" | wc -c)
echo "$(basename "$OUT") [features: ${FEATURES:-none}]: raw ${RAW_BEFORE} -> ${RAW_AFTER} bytes | gzip-9 ${GZ_BEFORE} -> ${GZ_AFTER} bytes"
