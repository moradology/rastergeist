# Changelog

All notable changes to the `rastergeist` npm package are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

Initial release.

### Added

- Browser-first streaming COG raster engine (Rust/WASM) with a zero-dependency ES module client
  (`rastergeist`), including the expression/formula compiler (`rastergeist/expr`).
- MapLibre GL custom layer (`rastergeist/maplibre`).
- STAC mosaic, GeoParquet and header-pack helpers (`rastergeist/stac`).
- Optional analysis WASM module (zonal statistics, contours, stencils).
- Tarball packaging (`scripts/pack-npm.sh`) and verification (`scripts/verify-npm-tarball.mjs`),
  and a tag-driven trusted-publishing release workflow.

### Fixed

- TypeScript declarations: the root `ExprBuilder`/`ExprRef` declarations now re-export the canonical
  `host/expr.d.ts` declarations, and `rastergeist/maplibre/internals` declares `TEXTURE_UNITS` and
  `frameGuardScope`.

[0.1.0]: https://github.com/moradology/rastergeist/releases/tag/v0.1.0
