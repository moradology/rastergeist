#!/usr/bin/env bash
# Check the stripped, Binaryen-optimized artifact. See docs/wasm-size.md.
set -euo pipefail

if (( $# > 1 )); then
  echo "usage: $0 [path/to/rg_wasm.wasm]" >&2
  exit 2
fi

if (( $# == 0 )); then
  cd "$(dirname "$0")/.."
  command -v wasm-opt >/dev/null || { echo "size check requires wasm-opt (Binaryen)" >&2; exit 2; }
  ./scripts/build-wasm.sh
  wasm=target/wasm32-unknown-unknown/release/rg_wasm.wasm
else
  wasm=$1
fi
if [[ ! -s "$wasm" || $(head -c 4 < "$wasm" | od -An -tx1 | tr -d '[:space:]') != 0061736d ]]; then
  echo "missing or invalid WASM file: $wasm" >&2
  exit 2
fi

raw=$(wc -c < "$wasm")
gzip9=$(gzip -9nc < "$wasm" | wc -c)
status=0
check() {
  local label=$1 actual=$2 baseline=$3 limit=$4
  printf '%s: %d bytes (%+d vs 9bdbefc, %+d vs ceiling %d)\n' \
    "$label" "$actual" "$((actual - baseline))" "$((actual - limit))" "$limit"
  if (( actual > limit )); then
    echo "$label exceeds size budget" >&2
    status=1
  fi
}
check raw "$raw" 3436427 3450000
check gzip-9 "$gzip9" 1267822 1280000
exit "$status"
