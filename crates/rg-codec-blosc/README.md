# rg-codec-blosc · `blosc.wasm`

Pure-Rust Blosc1 decoder (`#![forbid(unsafe_code)]`, zero C FFI, zero new crates: LZ4 and
BloscLZ are in-crate; Zlib = `flate2`/zlib-rs, Zstd = vendored `ruzstd`, both already in
`Cargo.lock`) plus `rg-codec-blosc-wasm`, a five-export cdylib that becomes `blosc.wasm`. JS
loads it lazily through `js/host/codecs.js`. `rg_wasm.wasm` does not depend on either crate.

## Format coverage

| Feature | Notes |
|---|---|
| Header | versions 1–2, 16 bytes, `versionlz == 1`; reserved flag `0x08` and Blosc2 extended header (`0x05`) rejected |
| Codecs | BloscLZ, LZ4, LZ4HC, Zlib (`zlib` feature), Zstd (`zstd` feature); Snappy → `UnsupportedCodec` |
| Filters | NOSHUFFLE, SHUFFLE, BITSHUFFLE, with C-Blosc's tail rules: `blocksize % typesize` bytes are never shuffled, and bitshuffle blocks whose element count isn't a multiple of 8 are stored verbatim |
| Splits | flag `0x10` plus the legacy rule (`typesize <= 16 && bsize/typesize >= 128 && !leftover`) |
| MEMCPYED | requires `cbytes == nbytes + 16` |
| Block order | out-of-order block starts (multi-threaded C-Blosc) are accepted; overlapping block ranges are rejected |

## Safety model

`Header::parse` validates every field against the actual input before any allocation:
`nbytes`/`blocksize`/`cbytes <= i32::MAX`, `16 <= cbytes <= src.len()`, `typesize != 0`,
`0 < blocksize <= (INT_MAX - 1020) / 3`, and the block-start table must fit in `cbytes`.
Then each block start must lie in `[16 + 4*nblocks, cbytes)`, each split length must fit
in the remaining bytes, every codec must produce exactly `neblock` bytes, and the
`[start, end)` ranges of all blocks must be pairwise disjoint. Memory is capped at the
caller's `dst` plus `min(blocksize, nbytes)` scratch, so a 2 GiB claim in a 30-byte input
returns `Truncated` without allocating anything. Zstd windows are capped at 8 MiB.

Errors come back as a `#[repr(i32)]` `Error` with stable codes −1…−17; the ABI adds −100
`BadArgs`. Tests: every truncation of 25 vectors, xor-flipping every payload byte of every
codec, 20 000 random header and body mutations, and targeted header and offset patches.

## Stateless lazy-codec ABI v1 (`crates/rg-codec-blosc-wasm`)

```
codec_abi_version() -> u32                        // 1
codec_alloc(len) -> ptr / codec_free(ptr, len)    // 16-byte aligned, host-owned buffers
codec_decoded_len(src, src_len) -> i32            // >= 0 size | < 0 error
codec_decode(src, src_len, dst, dst_cap) -> i32   // >= 0 bytes written | < 0 error
```

The module has zero imports, no handles, and no global decoder state, so it can be
evicted or re-instantiated whenever the host likes. `jpeg.wasm` and `jpeg2k.wasm` only need
to implement the same five exports to plug into the JS registry:

```js
import { createCodecRegistry } from "rastergeist/codecs";
const codecs = createCodecRegistry();              // { blosc: "../wasm/blosc.wasm" }
const bytes = await codecs.decode("blosc", chunk); // first call fetches + compiles
```

`worker.js` exposes the registry as `{type:"codecDecode", id, codec, bytes, maxBytes?}`,
which replies with `codecDecoded` (the result buffer is transferred) or `codecError`
(`code`, `message`).

## Size (`scripts/build-codec-wasm.sh`, rustc 1.100.1, opt-level 3, fat LTO, wasm-opt -O3)

| Build | raw | gzip -9 |
|---|---:|---:|
| `blosc.wasm` (BloscLZ + LZ4/LZ4HC + Zlib + Zstd) | **109 558 B** | **52 059 B** |
| `CODEC_FEATURES=none` (BloscLZ + LZ4/LZ4HC only) | 31 699 B | 13 478 B |

Roughly 46 KB raw comes from zlib-rs inflate (including CRC tables) and 39 KB from ruzstd.
Built with `-Os`/`-Oz` the full module shrinks only to 97 KB raw (47.5 KB gzip), but
bitshuffle decoding drops 40–85%, so O3 stays.

## Benchmarks

Data: 12-bit fluorescence frames stored as `uint16`, 256×256 and 512×512. Each frame has a
dark offset of 100 ADU, read noise σ = 2.5, and Gaussian "cells" with shot noise. Chunks
were encoded by real C-Blosc 1.21.6 at clevel 5 with default blocksizes
(`tools/gen_vectors.c`). Before any timing, every chunk is decoded and its FNV-1a-64 checked
against the C encoder's input (`benches/data/manifest.tsv`). Figures are uncompressed
MB/s (1e6 B/s), single thread, Apple M-series, measured in one session while the machine
was under load (loadavg ≈ 4); run-to-run spread is about ±10%.

| chunk | ratio | C-Blosc 1.21.6 native¹ | Rust native (best / median) | `blosc.wasm` in Node 24 (best / median / end-to-end²) |
|---|---:|---:|---:|---:|
| LZ4 + shuffle 256² | 1.84× | 1 726 | 3 675 / 2 888 | 3 252 / 2 859 / 2 708 |
| LZ4 + bitshuffle 256² | 2.00× | 1 816 | 1 119 / 990 | 1 210 / 1 141 / 1 214 |
| Zstd + shuffle 256² | 2.40× | 816 | 348 / 339 | 292 / 287 / 284 |
| Zlib + noshuffle 256² | 1.90× | 753 | 592 / 585 | 510 / 497 / 509 |
| memcpy 256² | 1.00× | 33 781 | 99 266 / 98 907 | 103 223 / 102 751 / 23 990 |
| LZ4 + shuffle 512² | 1.81× | 1 857 | 6 246 / 6 125 | 6 805 / 6 399 / 5 547 |
| LZ4 + bitshuffle 512² | 2.03× | 1 699 | 1 289 / 1 240 | 1 264 / 1 244 / 1 210 |
| Zstd + shuffle 512² | 2.47× | 826 | 375 / 370 | 280 / 278 / 276 |
| Zlib + noshuffle 512² | 1.91× | 706 | 654 / 646 | 492 / 473 / 477 |
| memcpy 512² | 1.00× | 34 802 | 85 554 / 82 309 | 76 108 / 67 994 / 11 936 |

¹ C-Blosc built `-O2` from the `blosc-src` 0.3.8 sources with homebrew LZ4/Zstd and system
zlib, best of 7×200. On arm64 that build uses the generic (non-NEON) shuffle code.
² End to end through `Codec.decode()`: copy into wasm memory, decode, copy out.

What the numbers show: byte-shuffled LZ4, the common Zarr/OME-Zarr setting, beats the C
reference both natively and in wasm. Bitshuffle runs at 0.65–0.75× C, Zlib at 0.7–0.9×, and
Zstd at about 0.35–0.45× (ruzstd versus libzstd). The memcpy rows only measure L2 bandwidth.

Reproduce:

```sh
cargo run --release --locked -p rg-codec-blosc --example bench          # native
scripts/build-codec-wasm.sh && BLOSC_WASM=target/codecs/blosc.wasm \
  node js/tests/bench_codecs.mjs                                        # wasm
crates/rg-codec-blosc/tools/gen_vectors.sh   # regenerate vectors + C timings (needs lz4/zstd)
```

The generator is deterministic; rerunning it reproduces all 10 bench chunks byte for byte.
`tests/data/vectors.bin` holds 285 C-Blosc vectors: 5 codecs × 3 filters × typesizes
{1,2,3,4,7,8,16,255} × split/no-split × leftover blocks, multi-threaded (out-of-order)
encodes, MEMCPYED, incompressible, all-zero, 7-byte and empty buffers.
