#!/usr/bin/env bash
# Default to the last main revision before PR #74. Auto needs a newer baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
ref=$(git rev-parse --verify --end-of-options "${MOSAIC_BASE:-2eb09e319703a7a6d56a652253f2ca0341a78690}^{commit}")
base="$PWD/target/mosaic-oracle/$ref"
mkdir -p "$base"
if [[ ! -f "$base/oracle.wasm" ]]; then
  git archive "$ref" | tar -x -C "$base"
  (cd "$base" && unset CARGO_TARGET_DIR && bash scripts/build-wasm.sh) >&2
  cp "$base/target/wasm32-unknown-unknown/release/rg_wasm.wasm" "$base/oracle.wasm"
fi
unset CARGO_TARGET_DIR
bash scripts/build-wasm.sh target/mosaic-oracle/candidate.wasm >&2
node js/tests/bench_mosaic_browser.mjs "$base" "$@"
