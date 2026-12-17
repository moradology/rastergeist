# Changelog

All notable changes to the `rastergeist` npm package are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-17

Initial release.

### Added

- Browser-first streaming COG raster engine (Rust/WASM) with a zero-dependency ES module client
  (`rastergeist`), including the expression/formula compiler (`rastergeist/expr`).
- Three shipping WASM profiles driven by `scripts/wasm-profiles.json` and feature-based selection
  (`init(canvas, { features })`): `display` (`rg_wasm.wasm`), `analysis` (`rg_analysis.wasm`:
  zonal statistics, contours, stencils), and `full` (`rg_full.wasm`: adds Kerchunk/Icechunk
  virtual Zarr and `PixelGrid2D`), with strict ABI v6 and capability-mask verification.
- MapLibre GL custom layer (`rastergeist/maplibre`) and STAC mosaic, GeoParquet, and header-pack
  helpers (`rastergeist/stac`, `rastergeist/stac/viewport-controller`), with shared mosaic binding
  limits (`4,096` aggregate binding cap).
- Bundler-compatible static `new Worker(new URL(...))` and per-profile literal WASM URLs, plus the
  `rastergeist-copy-assets` CLI for non-worker-aware bundlers (e.g. esbuild).
- Worker-safe authentication and network resilience: `createRequestContext()` with per-route
  headers/signing hooks, single-flight credential refresh across planner and decode workers,
  access-scoped cache isolation (in-memory, OPFS, and IndexedDB), signed URL redaction across
  telemetry/errors/share links, bounded HTTP `429`/`503` throttling with `Retry-After` and shared
  per-origin cooldowns, configurable `rangeMode` (`"compatible"` / `"strict"`), and typed redacted
  `requestError` diagnostics.
- Consumer developer guide (`docs/developer-guide.md`) with CI type-checked examples, cross-browser
  native WebGL2 CI smoke gate (Chromium, Firefox, and macOS WebKit), pinned Binaryen WASM size
  budget gate (`docs/wasm-size.md`), verified npm tarball packaging (`scripts/pack-npm.sh`,
  `scripts/verify-npm-tarball.mjs`, `scripts/test-vite-tarball.mjs`), and a tag-driven OIDC
  trusted-publishing release workflow (`.github/workflows/release.yml`).

### Fixed

- Firefox native WebGL2 rendering: relaxed the static `HIGH_INT` metadata floor to the GLSL ES
  3.00 §4.5.2 spec minimum (`24`-bit) while keeping runtime 32-bit `df64` and `R32UI` XOR/LUT
  readback probes intact.
- Runtime startup and recovery: pre-flight SIMD128 and canvas/2D readiness checks with classified
  `STARTUP_ERROR` codes, worker spawn before `transferControlToOffscreen()`, bounded single-retry
  `DecodePool` fallback, WebGL allocation rollback + `WEBGL_lose_context` guard, and NUL-terminated
  WASM ABI error buffers.
- TypeScript declarations: canonical `host/expr.d.ts` re-exports, `maplibre/internals`
  `TEXTURE_UNITS` and `frameGuardScope`, and full `RequestContext`/`RequestError`/`features` types.

[0.1.0]: https://github.com/moradology/rastergeist/releases/tag/v0.1.0
