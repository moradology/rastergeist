// Shared input caps for the client (`rastergeist.js`), the worker host (`host/worker.js`) and
// the STAC mosaic builder (`stac/mosaic.js`). They mirror the engine's submission limits
// (`rg_submit_*` in crates/rg-wasm); keep them in sync. Zero dependencies.

/** Max source URLs (bands) per layer or per mosaic scene. */
export const MAX_SOURCES = 16;
/** Worker name for `MAX_SOURCES`: inputs per `run`/viewport/probe submission. */
export const MAX_INPUTS = MAX_SOURCES;
/** Max band inputs per mosaic scene; equals `MAX_SOURCES`. */
export const MAX_SCENE_INPUTS = MAX_SOURCES;
/** Max painter scenes per mosaic, matching `rg_submit_native_mosaic_3857`. */
export const MAX_MOSAIC_SCENES = 256;
/** Max total inputs across all scenes of one mosaic, matching `rg_submit_native_mosaic_3857`. */
export const MAX_MOSAIC_INPUTS = 4096;
