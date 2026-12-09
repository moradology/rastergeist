/** Max source URLs (bands) per layer or per mosaic scene. */
export declare const MAX_SOURCES: 16;
/** Worker name for `MAX_SOURCES`: inputs per `run`/viewport/probe submission. */
export declare const MAX_INPUTS: 16;
/** Max band inputs per mosaic scene; equals `MAX_SOURCES`. */
export declare const MAX_SCENE_INPUTS: 16;
/** Max painter scenes per mosaic, matching `rg_submit_native_mosaic_3857`. */
export declare const MAX_MOSAIC_SCENES: 256;
/** Max total inputs across all scenes of one mosaic, matching `rg_submit_native_mosaic_3857`. */
export declare const MAX_MOSAIC_INPUTS: 4096;
