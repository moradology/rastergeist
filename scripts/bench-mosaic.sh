#!/usr/bin/env bash
# Compare the working tree with the last main revision before PR #74.
set -euo pipefail
cd "$(dirname "$0")/.."
ref=2eb09e319703a7a6d56a652253f2ca0341a78690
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
