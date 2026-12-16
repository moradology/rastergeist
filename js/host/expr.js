// Fluent expression builder + lightweight formula parser compiling primitive raster math
// (`+`, `-`, `*`, `/`, `>`, `<`, `where`, `clamp`, `abs`, `sqrt`, `log10`, `coalesce`)
// into Rastergeist's compact binary SSA IR (deduplicated via CSE in Rust/WASM).

const TAG = {
  BAND: 0,
  CONST: 1,
  ADD: 2,
  SUB: 3,
  MUL: 4,
  DIV: 5,
  ABS: 6,
  SQRT: 7,
  LOG10: 8,
  CLAMP: 9,
  CMP_GT: 10,
  CMP_LT: 11,
  SELECT: 12,
  COALESCE: 13,
  IS_VALID: 14,
};

const SPATIAL_TAG = {
  FOCAL_MEAN: 15,
  FOCAL_MIN: 16,
  FOCAL_MAX: 17,
  FOCAL_STD: 18,
  SLOPE: 19,
  ASPECT: 20,
  TRI: 21,
  TPI: 22,
  ROUGHNESS: 23,
  LEE: 24,
  GAMMA_MAP: 25,
};

const SPATIAL_WIRE_VERSION = 1;
const MAX_STENCIL_RADIUS = 64;

function windowToRadius(diameter, name) {
  if (typeof diameter !== "number" || !Number.isFinite(diameter) || !Number.isInteger(diameter)) {
    throw new Error(`${name} window diameter must be a finite integer`);
  }
  if (diameter < 3 || diameter % 2 === 0) {
    throw new Error(`${name} window diameter must be an odd integer >= 3`);
  }
  const radius = (diameter - 1) / 2;
  if (radius > MAX_STENCIL_RADIUS) {
    throw new Error(`${name} window radius ${radius} exceeds maximum ${MAX_STENCIL_RADIUS}`);
  }
  return radius;
}

function validateLooks(looks, name) {
  const f32 = typeof looks === "number" ? Math.fround(looks) : NaN;
  if (!Number.isFinite(looks) || looks <= 0 || !Number.isFinite(f32) || f32 <= 0) {
    throw new Error(`${name} looks must be finite and positive in f32`);
  }
  return looks;
}

export class ExprRef {
  constructor(builder, id) {
    this._b = builder;
    this.id = id;
  }
  add(other) { return this._b.add(this, other); }
  sub(other) { return this._b.sub(this, other); }
  mul(other) { return this._b.mul(this, other); }
  div(other) { return this._b.div(this, other); }
  gt(other) { return this._b.gt(this, other); }
  lt(other) { return this._b.lt(this, other); }
  abs() { return this._b.abs(this); }
  sqrt() { return this._b.sqrt(this); }
  log10() { return this._b.log10(this); }
  clamp(lo, hi) { return this._b.clamp(this, lo, hi); }
  coalesce(other) { return this._b.coalesce(this, other); }
  focalMean(window) { return this._b.focalMean(this, window); }
  focalMin(window) { return this._b.focalMin(this, window); }
  focalMax(window) { return this._b.focalMax(this, window); }
  focalStd(window) { return this._b.focalStd(this, window); }
  slope() { return this._b.slope(this); }
  aspect() { return this._b.aspect(this); }
  tri() { return this._b.tri(this); }
  tpi(window) { return this._b.tpi(this, window); }
  roughness() { return this._b.roughness(this); }
  lee(window, looks) { return this._b.lee(this, window, looks); }
  gammaMap(window, looks) { return this._b.gammaMap(this, window, looks); }
}

export class ExprBuilder {
  constructor() {
    this.nodes = [];
    this._hasSpatial = false;
  }
  _push(node) {
    const id = this.nodes.length;
    if (node[0] >= SPATIAL_TAG.FOCAL_MEAN) this._hasSpatial = true;
    this.nodes.push(node);
    return new ExprRef(this, id);
  }
  _asRef(x) {
    return typeof x === "number" ? this.const(x) : x;
  }
  band(inputIdx, scale = 1.0, addOffset = 0.0) {
    return this._push([TAG.BAND, inputIdx, scale, addOffset]);
  }
  const(val) {
    return this._push([TAG.CONST, val]);
  }
  add(a, b) { return this._push([TAG.ADD, this._asRef(a).id, this._asRef(b).id]); }
  sub(a, b) { return this._push([TAG.SUB, this._asRef(a).id, this._asRef(b).id]); }
  mul(a, b) { return this._push([TAG.MUL, this._asRef(a).id, this._asRef(b).id]); }
  div(a, b) { return this._push([TAG.DIV, this._asRef(a).id, this._asRef(b).id]); }
  abs(x) { return this._push([TAG.ABS, this._asRef(x).id]); }
  sqrt(x) { return this._push([TAG.SQRT, this._asRef(x).id]); }
  log10(x) { return this._push([TAG.LOG10, this._asRef(x).id]); }
  clamp(x, lo, hi) { return this._push([TAG.CLAMP, this._asRef(x).id, lo, hi]); }
  gt(a, b) { return this._push([TAG.CMP_GT, this._asRef(a).id, this._asRef(b).id]); }
  lt(a, b) { return this._push([TAG.CMP_LT, this._asRef(a).id, this._asRef(b).id]); }
  where(cond, thenV, elseV) {
    return this._push([TAG.SELECT, this._asRef(cond).id, this._asRef(thenV).id, this._asRef(elseV).id]);
  }
  coalesce(a, b) { return this._push([TAG.COALESCE, this._asRef(a).id, this._asRef(b).id]); }
  isValid(x) { return this._push([TAG.IS_VALID, this._asRef(x).id]); }
  focalMean(x, window) { return this._push([SPATIAL_TAG.FOCAL_MEAN, this._asRef(x).id, windowToRadius(window, "focal_mean")]); }
  focalMin(x, window) { return this._push([SPATIAL_TAG.FOCAL_MIN, this._asRef(x).id, windowToRadius(window, "focal_min")]); }
  focalMax(x, window) { return this._push([SPATIAL_TAG.FOCAL_MAX, this._asRef(x).id, windowToRadius(window, "focal_max")]); }
  focalStd(x, window) { return this._push([SPATIAL_TAG.FOCAL_STD, this._asRef(x).id, windowToRadius(window, "focal_std")]); }
  slope(x) { return this._push([SPATIAL_TAG.SLOPE, this._asRef(x).id]); }
  aspect(x) { return this._push([SPATIAL_TAG.ASPECT, this._asRef(x).id]); }
  tri(x) { return this._push([SPATIAL_TAG.TRI, this._asRef(x).id]); }
  tpi(x, window) { return this._push([SPATIAL_TAG.TPI, this._asRef(x).id, windowToRadius(window, "tpi")]); }
  roughness(x) { return this._push([SPATIAL_TAG.ROUGHNESS, this._asRef(x).id]); }
  lee(x, window, looks) {
    return this._push([SPATIAL_TAG.LEE, this._asRef(x).id, windowToRadius(window, "lee"), validateLooks(looks, "lee")]);
  }
  gammaMap(x, window, looks) {
    return this._push([SPATIAL_TAG.GAMMA_MAP, this._asRef(x).id, windowToRadius(window, "gamma_map"), validateLooks(looks, "gamma_map")]);
  }

  /** Encode all pushed nodes into Rastergeist's compact little-endian binary IR. */
  encode() {
    const out = [];
    const pushU8 = (v) => out.push(v & 0xff);
    const pushU16 = (v) => { out.push(v & 0xff, (v >> 8) & 0xff); };
    const f32buf = new ArrayBuffer(4);
    const f32dv = new DataView(f32buf);
    const f32u8 = new Uint8Array(f32buf);
    const pushF32 = (v) => {
      f32dv.setFloat32(0, v, true);
      out.push(f32u8[0], f32u8[1], f32u8[2], f32u8[3]);
    };

    if (this._hasSpatial) {
      pushU16(0);
      pushU8(SPATIAL_WIRE_VERSION);
    }
    pushU16(this.nodes.length);
    for (const n of this.nodes) {
      const tag = n[0];
      pushU8(tag);
      switch (tag) {
        case TAG.BAND: pushU8(n[1]); pushF32(n[2]); pushF32(n[3]); break;
        case TAG.CONST: pushF32(n[1]); break;
        case TAG.ADD: case TAG.SUB: case TAG.MUL: case TAG.DIV:
        case TAG.CMP_GT: case TAG.CMP_LT: case TAG.COALESCE:
          pushU16(n[1]); pushU16(n[2]); break;
        case TAG.ABS: case TAG.SQRT: case TAG.LOG10: case TAG.IS_VALID:
        case SPATIAL_TAG.SLOPE: case SPATIAL_TAG.ASPECT:
        case SPATIAL_TAG.TRI: case SPATIAL_TAG.ROUGHNESS:
          pushU16(n[1]); break;
        case TAG.CLAMP: pushU16(n[1]); pushF32(n[2]); pushF32(n[3]); break;
        case TAG.SELECT: pushU16(n[1]); pushU16(n[2]); pushU16(n[3]); break;
        case SPATIAL_TAG.FOCAL_MEAN: case SPATIAL_TAG.FOCAL_MIN: case SPATIAL_TAG.FOCAL_MAX:
        case SPATIAL_TAG.FOCAL_STD: case SPATIAL_TAG.TPI:
          pushU16(n[1]); pushU16(n[2]); break;
        case SPATIAL_TAG.LEE: case SPATIAL_TAG.GAMMA_MAP:
          pushU16(n[1]); pushU16(n[2]); pushF32(n[3]); break;
        default: throw new Error(`Unknown IR tag ${tag}`);
      }
    }
    return new Uint8Array(out);
  }
}

/**
 * Compile a human-readable formula string (e.g. `(nir - red) / (nir + red)`) into binary IR.
 * `env` maps variable names to `{ idx, scale?, addOffset? }`.
 */
export function compileFormula(src, env) {
  const tokens = [];
  const re = /\s*(?:(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|([+\-*/(),<>]))/y;
  let pos = 0;
  while (pos < src.length) {
    re.lastIndex = pos;
    const m = re.exec(src);
    if (!m) throw new Error(`Unexpected token near "${src.slice(pos, pos + 16)}"`);
    pos = re.lastIndex;
    if (m[1] !== undefined) tokens.push({ t: "num", v: Number(m[1]) });
    else if (m[2] !== undefined) tokens.push({ t: "id", v: m[2] });
    else if (m[3] !== undefined) tokens.push({ t: "op", v: m[3] });
  }

  let i = 0;
  const peek = () => tokens[i];
  const take = () => tokens[i++];
  const expect = (op) => {
    const tok = take();
    if (!tok || tok.t !== "op" || tok.v !== op) throw new Error(`Expected '${op}'`);
  };

  const b = new ExprBuilder();

  function parseCmp() {
    let left = parseAdd();
    while (peek()?.t === "op" && (peek().v === ">" || peek().v === "<")) {
      const op = take().v;
      const right = parseAdd();
      left = op === ">" ? b.gt(left, right) : b.lt(left, right);
    }
    return left;
  }

  function parseAdd() {
    let left = parseMul();
    while (peek()?.t === "op" && (peek().v === "+" || peek().v === "-")) {
      const op = take().v;
      const right = parseMul();
      left = op === "+" ? b.add(left, right) : b.sub(left, right);
    }
    return left;
  }

  function parseMul() {
    let left = parseUnary();
    while (peek()?.t === "op" && (peek().v === "*" || peek().v === "/")) {
      const op = take().v;
      const right = parseUnary();
      left = op === "*" ? b.mul(left, right) : b.div(left, right);
    }
    return left;
  }

  function parseUnary() {
    if (peek()?.t === "op" && peek().v === "-") {
      take();
      if (peek()?.t === "num") return b.const(-take().v);
      return b.sub(b.const(0), parseUnary());
    }
    return parsePrimary();
  }

  function parseArgs() {
    expect("(");
    const args = [];
    if (!(peek()?.t === "op" && peek().v === ")")) {
      args.push(parseCmp());
      while (peek()?.t === "op" && peek().v === ",") {
        take();
        args.push(parseCmp());
      }
    }
    expect(")");
    return args;
  }

  function parsePrimary() {
    const tok = peek();
    if (!tok) throw new Error("Unexpected end of expression");
    if (tok.t === "num") { take(); return b.const(tok.v); }
    if (tok.t === "op" && tok.v === "(") {
      take();
      const inner = parseCmp();
      expect(")");
      return inner;
    }
    if (tok.t === "id") {
      const name = take().v;
      if (peek()?.t === "op" && peek().v === "(") {
        const fn = name.toLowerCase();
        const args = parseArgs();
        if (fn === "abs" && args.length === 1) return b.abs(args[0]);
        if (fn === "sqrt" && args.length === 1) return b.sqrt(args[0]);
        if (fn === "log10" && args.length === 1) return b.log10(args[0]);
        if (fn === "is_valid" && args.length === 1) return b.isValid(args[0]);
        if (fn === "coalesce" && args.length === 2) return b.coalesce(args[0], args[1]);
        if (fn === "where" && args.length === 3) return b.where(args[0], args[1], args[2]);
        if (fn === "clamp" && args.length === 3) {
          const loNode = b.nodes[args[1].id];
          const hiNode = b.nodes[args[2].id];
          if (loNode[0] !== TAG.CONST || hiNode[0] !== TAG.CONST) {
            throw new Error("clamp(x, lo, hi) requires constant lo/hi");
          }
          return b.clamp(args[0], loNode[1], hiNode[1]);
        }
        const constArg = (idx, label) => {
          const node = b.nodes[args[idx].id];
          if (node[0] !== TAG.CONST) {
            throw new Error(`${fn} requires constant ${label}`);
          }
          return node[1];
        };
        if (fn === "slope" && args.length === 1) return b.slope(args[0]);
        if (fn === "aspect" && args.length === 1) return b.aspect(args[0]);
        if (fn === "tri" && args.length === 1) return b.tri(args[0]);
        if (fn === "roughness" && args.length === 1) return b.roughness(args[0]);
        if (fn === "tpi" && args.length === 2) return b.tpi(args[0], constArg(1, "window"));
        if (fn === "focal_mean" && args.length === 2) return b.focalMean(args[0], constArg(1, "window"));
        if (fn === "focal_min" && args.length === 2) return b.focalMin(args[0], constArg(1, "window"));
        if (fn === "focal_max" && args.length === 2) return b.focalMax(args[0], constArg(1, "window"));
        if (fn === "focal_std" && args.length === 2) return b.focalStd(args[0], constArg(1, "window"));
        if (fn === "lee" && args.length === 3) {
          return b.lee(args[0], constArg(1, "window"), constArg(2, "looks"));
        }
        if (fn === "gamma_map" && args.length === 3) {
          return b.gammaMap(args[0], constArg(1, "window"), constArg(2, "looks"));
        }
        throw new Error(`Unknown function ${name}(${args.length} args)`);
      }
      const spec = env[name];
      if (spec === undefined || spec === null) {
        throw new Error(`Unknown band "${name}" (available: ${Object.keys(env).join(", ")})`);
      }
      if (typeof spec === "number") return b.band(spec, 1.0, 0.0);
      return b.band(spec.idx, spec.scale ?? 1.0, spec.addOffset ?? 0.0);
    }
    throw new Error(`Unexpected token "${tok.v}"`);
  }

  parseCmp();
  if (i < tokens.length) throw new Error(`Trailing token "${tokens[i].v}"`);
  return b.encode();
}
