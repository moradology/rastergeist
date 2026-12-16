#!/usr/bin/env bash
# Install the pinned Binaryen (wasm-opt) on a Linux x86_64 CI runner and put it on PATH.
# taiki-e/install-action has no wasm-opt manifest, so fetch the release and verify its digest.
set -euo pipefail

VERSION=version_134.a
SHA256=1d36402f83ccef82f7d53ed5cc4a1f55b73b4e9e141e469397cdcdc33d46f6dd
NAME="binaryen-${VERSION}-x86_64-linux.tar.gz"
DEST="${RUNNER_TEMP:-/tmp}/binaryen"

mkdir -p "$DEST"
curl -fsSL --retry 3 -o "$DEST/$NAME" "https://github.com/WebAssembly/binaryen/releases/download/${VERSION}/${NAME}"
echo "${SHA256}  $DEST/$NAME" | sha256sum -c -
tar -xzf "$DEST/$NAME" -C "$DEST" --strip-components=1
echo "$DEST/bin" >> "${GITHUB_PATH:?GITHUB_PATH must be set}"
"$DEST/bin/wasm-opt" --version
