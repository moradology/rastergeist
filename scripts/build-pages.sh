#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
./scripts/build-wasm.sh

rm -rf dist
mkdir -p dist/host dist/wasm

cp js/demo/map.html dist/index.html
cp js/demo/index.html dist/stream.html
cp js/host/worker.js dist/host/worker.js
cp js/host/expr.js dist/host/expr.js
cp target/wasm32-unknown-unknown/release/rg_wasm.wasm dist/wasm/rg_wasm.wasm

echo "Built static GitHub Pages bundle in dist/:"
ls -lh dist dist/host dist/wasm
