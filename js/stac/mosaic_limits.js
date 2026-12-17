// Pure mosaic admission limits shared by the STAC builder, the client and the worker.
// Rust (`crates/rg-session/src/limits.rs`, read at runtime via `Abi.limits()`) is authoritative:
// the snapshot below only lets hosts reject early, before the engine is initialized. A test pins it
// to the live engine values.

/** Pre-init copy of the engine's mosaic limits. */
export const MOSAIC_LIMITS = Object.freeze({
  maxScenes: 1024,
  maxInputsPerScene: 256,
  maxMosaicInputs: 4096,
});

/**
 * Scenes that fit a fixed-width mosaic: `min(requestedCap, maxScenes, floor(maxMosaicInputs / bandsPerScene))`.
 * `requestedCap` may be omitted/non-finite (no caller cap). A custom cap can only lower the ceiling.
 */
export function mosaicSceneBudget(bandsPerScene, requestedCap, limits = MOSAIC_LIMITS) {
  const bands = Math.max(1, Math.floor(bandsPerScene));
  if (bands > limits.maxInputsPerScene) return 0;
  let cap = Math.min(limits.maxScenes, Math.floor(limits.maxMosaicInputs / bands));
  if (typeof requestedCap === "number" && Number.isFinite(requestedCap)) cap = Math.min(cap, Math.max(0, Math.floor(requestedCap)));
  return cap;
}

/**
 * Validate per-scene input counts (bottom first) against `limits`, never truncating.
 * Returns the total binding count; throws `RangeError` on any violation.
 */
export function checkMosaicCounts(counts, limits = MOSAIC_LIMITS, maxScenes = limits.maxScenes) {
  if (!Array.isArray(counts) || !counts.length || counts.length > maxScenes) {
    throw new RangeError(`mosaic needs 1..${maxScenes} scenes`);
  }
  let total = 0;
  for (const n of counts) {
    if (n > limits.maxInputsPerScene) throw new RangeError(`A mosaic scene has more than ${limits.maxInputsPerScene} inputs`);
    total += n;
  }
  if (total > limits.maxMosaicInputs) {
    throw new RangeError(`Too many mosaic inputs (${total} > ${limits.maxMosaicInputs})`);
  }
  return total;
}

/** Input counts of raw scene values (`url` strings, `{ url }`, or `{ inputs: [...] }`). */
export function mosaicSceneCounts(scenes) {
  return scenes.map((scene) => {
    if (typeof scene === "string") return 1;
    const inputs = scene?.inputs ?? (scene?.url !== undefined ? [scene] : null);
    return Array.isArray(inputs) ? inputs.length : 0;
  });
}
