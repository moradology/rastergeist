#!/usr/bin/env bash
# Regenerate reference vectors + bench chunks with the real C-Blosc 1.21.6 encoder.
# Needs: the blosc-src crate source in the cargo registry cache, and lz4/zstd/zlib
# headers+libs (e.g. `brew install lz4 zstd`). The built binary is never committed.
set -euo pipefail
cd "$(dirname "$0")/.."
BLOSC=${BLOSC_SRC:-$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/blosc-src-0.3.8/c-blosc/blosc | head -1)}
PREFIX=${DEPS_PREFIX:-$(brew --prefix 2>/dev/null || echo /usr/local)}
OUT=$(mktemp -d)
mkdir -p tests/data benches/data
cc -O2 -DHAVE_LZ4 -DHAVE_ZLIB -DHAVE_ZSTD -I"$BLOSC" -I"$PREFIX/include" \
  "$BLOSC"/blosc.c "$BLOSC"/blosclz.c "$BLOSC"/fastcopy.c "$BLOSC"/shuffle.c \
  "$BLOSC"/shuffle-generic.c "$BLOSC"/bitshuffle-generic.c \
  tools/gen_vectors.c -L"$PREFIX/lib" -llz4 -lzstd -lz -lpthread -lm -o "$OUT/gen_vectors"
"$OUT/gen_vectors" .
rm -rf "$OUT"
