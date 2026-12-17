export interface MosaicLimits {
  readonly maxScenes: number;
  readonly maxInputsPerScene: number;
  readonly maxMosaicInputs: number;
}
export const MOSAIC_LIMITS: MosaicLimits;
export function mosaicSceneBudget(bandsPerScene: number, requestedCap?: number, limits?: MosaicLimits): number;
export function checkMosaicCounts(counts: readonly number[], limits?: MosaicLimits, maxScenes?: number): number;
export function mosaicSceneCounts(scenes: readonly unknown[]): number[];
