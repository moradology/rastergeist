// Fluent expression builder and formula compiler emitting Rastergeist's binary IR.

export type Operand = ExprRef | number;

export declare class ExprRef {
  constructor(builder: ExprBuilder, id: number);
  readonly id: number;
  add(other: Operand): ExprRef;
  sub(other: Operand): ExprRef;
  mul(other: Operand): ExprRef;
  div(other: Operand): ExprRef;
  gt(other: Operand): ExprRef;
  lt(other: Operand): ExprRef;
  abs(): ExprRef;
  sqrt(): ExprRef;
  log10(): ExprRef;
  clamp(lo: number, hi: number): ExprRef;
  coalesce(other: Operand): ExprRef;
  focalMean(window: number): ExprRef;
  focalMin(window: number): ExprRef;
  focalMax(window: number): ExprRef;
  focalStd(window: number): ExprRef;
  slope(): ExprRef;
  aspect(): ExprRef;
  tri(): ExprRef;
  tpi(window: number): ExprRef;
  roughness(): ExprRef;
  lee(window: number, looks: number): ExprRef;
  gammaMap(window: number, looks: number): ExprRef;
}

export declare class ExprBuilder {
  constructor();
  /** Raw IR nodes in push order. */
  nodes: number[][];
  /** Input band `inputIdx`, decoded as `(raw + addOffset) * scale` (STAC `offset / scale` gives `addOffset`). */
  band(inputIdx: number, scale?: number, addOffset?: number): ExprRef;
  const(val: number): ExprRef;
  add(a: Operand, b: Operand): ExprRef;
  sub(a: Operand, b: Operand): ExprRef;
  mul(a: Operand, b: Operand): ExprRef;
  div(a: Operand, b: Operand): ExprRef;
  abs(x: Operand): ExprRef;
  sqrt(x: Operand): ExprRef;
  log10(x: Operand): ExprRef;
  clamp(x: Operand, lo: number, hi: number): ExprRef;
  gt(a: Operand, b: Operand): ExprRef;
  lt(a: Operand, b: Operand): ExprRef;
  where(cond: Operand, thenV: Operand, elseV: Operand): ExprRef;
  coalesce(a: Operand, b: Operand): ExprRef;
  isValid(x: Operand): ExprRef;
  focalMean(x: Operand, window: number): ExprRef;
  focalMin(x: Operand, window: number): ExprRef;
  focalMax(x: Operand, window: number): ExprRef;
  focalStd(x: Operand, window: number): ExprRef;
  slope(x: Operand): ExprRef;
  aspect(x: Operand): ExprRef;
  tri(x: Operand): ExprRef;
  tpi(x: Operand, window: number): ExprRef;
  roughness(x: Operand): ExprRef;
  lee(x: Operand, window: number, looks: number): ExprRef;
  gammaMap(x: Operand, window: number, looks: number): ExprRef;
  /** Encode every pushed node into the compact little-endian binary IR. */
  encode(): Uint8Array;
}

export interface FormulaBinding {
  /** Input band index. */
  idx: number;
  scale?: number;
  addOffset?: number;
}

/**
 * Compile e.g. `(nir - red) / (nir + red)` into binary IR; `env` maps names to bands
 * (a bare number is the band index with scale 1, offset 0).
 */
export declare function compileFormula(src: string, env: Record<string, FormulaBinding | number>): Uint8Array;
