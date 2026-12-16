import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Abi, POLL } from "../host/abi.js";
import { ExprBuilder, compileFormula } from "../host/expr.js";
import { buildRegisteredTiff128 } from "./registered_tiff.mjs";

// Locate the feature-enabled WASM (built via RG_WASM_FEATURES=stencils or build-pages.sh)
// and the default WASM (without stencils).
const STENCIL_WASM_CANDIDATES = [
  process.env.RG_STENCILS_WASM,
  new URL("../../target/wasm32-unknown-unknown/release/rg_stencils.wasm", import.meta.url),
  new URL("../../dist/wasm/rg_analysis.wasm", import.meta.url),
  new URL("../../target/wasm32-unknown-unknown/release/rg_wasm.wasm", import.meta.url),
].filter(Boolean);

const DEFAULT_WASM_CANDIDATES = [
  process.env.RG_DEFAULT_WASM,
  new URL("../../target/wasm32-unknown-unknown/release/rg_wasm.wasm", import.meta.url),
  new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url),
].filter(Boolean);

async function loadWasm(candidates, wantStencils) {
  for (const loc of candidates) {
    if (!existsSync(loc)) continue;
    const bytes = await readFile(loc);
    const { instance: { exports } } = await WebAssembly.instantiate(bytes);
    const has = Boolean(exports.rg_analysis_features?.() & 4);
    if (has === wantStencils) return { exports, loc };
  }
  return null;
}

/** Decode Rastergeist's R32ui-packed float (`0` => invalid/NaN, otherwise `word ^ 0x7f800000` -> f32). */
const f32Buf = new ArrayBuffer(4);
const f32U32 = new Uint32Array(f32Buf);
const f32View = new Float32Array(f32Buf);
function decodeR32ui(word) {
  if (word === 0) return null;
  f32U32[0] = (word ^ 0x7f800000) >>> 0;
  return f32View[0];
}

function makeEngine(t, wasm) {
  const abi = new Abi(wasm, wasm.rg_engine_new(1 << 24, 1));
  const ptr = wasm.rg_alloc(1 << 18);
  t.after(() => {
    wasm.rg_free(ptr, 1 << 18);
    wasm.rg_free(abi.inPtr, abi.inCap);
    wasm.rg_free(abi.outPtr, abi.outCap);
    wasm.rg_engine_free(abi.handle);
  });
  return { abi, ptr };
}

test("JS formula and fluent builder encode pointwise unchanged and spatial with v1 envelope", () => {
  // 1. Pure pointwise formula MUST NOT emit the 0u16 spatial envelope and matches frozen legacy golden.
  const pw = compileFormula("nir - red", { nir: 0, red: 1 });
  const pwView = new DataView(pw.buffer, pw.byteOffset, pw.byteLength);
  assert.notEqual(pwView.getUint16(0, true), 0, "pointwise IR must use legacy nonzero node count");

  const bPw = new ExprBuilder();
  bPw.band(0).sub(bPw.band(1));
  assert.deepEqual(pw, bPw.encode(), "pointwise formula and fluent IR must be byte-identical");

  // Frozen legacy pointwise bytecode golden for `nir - red` (3 nodes: BAND(0,1,0), BAND(1,1,0), SUB(0,1)).
  const FROZEN_SUB_GOLDEN = new Uint8Array([
    3, 0,
    0, 0, 0, 0, 128, 63, 0, 0, 0, 0,
    0, 1, 0, 0, 128, 63, 0, 0, 0, 0,
    3, 0, 0, 1, 0,
  ]);
  assert.deepEqual(pw, FROZEN_SUB_GOLDEN, "legacy pointwise IR bytes must remain frozen");

  // 2. All 11 stencil ops emit the exact spatial envelope: u16(0), u8(1), u16(count).
  const cases = [
    ["focal_mean(b0, 5)", (b) => b.band(0).focalMean(5), 15],
    ["focal_min(b0, 5)", (b) => b.band(0).focalMin(5), 16],
    ["focal_max(b0, 5)", (b) => b.band(0).focalMax(5), 17],
    ["focal_std(b0, 5)", (b) => b.band(0).focalStd(5), 18],
    ["slope(b0)", (b) => b.band(0).slope(), 19],
    ["aspect(b0)", (b) => b.band(0).aspect(), 20],
    ["tri(b0)", (b) => b.band(0).tri(), 21],
    ["tpi(b0, 5)", (b) => b.band(0).tpi(5), 22],
    ["roughness(b0)", (b) => b.band(0).roughness(), 23],
    ["lee(b0, 5, 4)", (b) => b.band(0).lee(5, 4), 24],
    ["gamma_map(b0, 5, 4)", (b) => b.band(0).gammaMap(5, 4), 25],
  ];

  for (const [formula, buildFn, expectedTag] of cases) {
    const fromFormula = compileFormula(formula, { b0: 0 });
    const fb = new ExprBuilder();
    buildFn(fb);
    const fromFluent = fb.encode();
    // Note: compileFormula pushes const nodes for numeric args, so verify envelope + fluent parity separately.
    const dv = new DataView(fromFluent.buffer, fromFluent.byteOffset, fromFluent.byteLength);
    assert.equal(dv.getUint16(0, true), 0, `${formula}: envelope marker must be 0u16`);
    assert.equal(dv.getUint8(2), 1, `${formula}: spatial version must be 1`);
    assert.equal(dv.getUint16(3, true), 2, `${formula}: fluent should have 2 nodes`);
    // Node 0 is BAND (1 + 9 = 10 bytes), so node 1 tag is at byte 5 + 10 = 15.
    assert.equal(dv.getUint8(15), expectedTag, `${formula}: unexpected spatial opcode tag`);

    const fdv = new DataView(fromFormula.buffer, fromFormula.byteOffset, fromFormula.byteLength);
    assert.equal(fdv.getUint16(0, true), 0, `${formula}: formula envelope marker must be 0u16`);
    assert.equal(fdv.getUint8(2), 1, `${formula}: formula spatial version must be 1`);
  }

  // 3. Invalid parameters throw cleanly in JS.
  assert.throws(() => compileFormula("focal_mean(b0, 4)", { b0: 0 }), /odd integer/);
  assert.throws(() => compileFormula("focal_mean(b0, 1)", { b0: 0 }), /odd integer/);
  assert.throws(() => compileFormula("focal_mean(b0, 3.5)", { b0: 0 }), /finite integer/);
  assert.throws(() => compileFormula("focal_mean(b0, 131)", { b0: 0 }), /exceeds maximum/);
  assert.throws(() => compileFormula("lee(b0, 5, 0)", { b0: 0 }), /positive/);
  assert.throws(() => compileFormula("gamma_map(b0, 5, -2)", { b0: 0 }), /positive/);
  assert.throws(() => compileFormula("lee(b0, 5, 1e-50)", { b0: 0 }), /positive/);
  assert.throws(() => compileFormula("lee(b0, 5, 1e40)", { b0: 0 }), /positive/);
  assert.throws(() => compileFormula("gamma_map(b0, 5, 1e-50)", { b0: 0 }), /positive/);
  assert.throws(() => compileFormula("gamma_map(b0, 5, 1e40)", { b0: 0 }), /positive/);
  assert.throws(() => new ExprBuilder().band(0).lee(5, 1e-50), /positive/);
  assert.throws(() => new ExprBuilder().band(0).gammaMap(5, 1e40), /positive/);
  assert.throws(() => compileFormula("focal_mean(b0, b0)", { b0: 0 }), /constant/);
});

test("default WASM reports supportsStencils=false and cleanly rejects spatial IR", async (t) => {
  const loaded = await loadWasm(DEFAULT_WASM_CANDIDATES, false);
  if (!loaded) {
    t.skip("default (non-stencils) rg_wasm.wasm not built");
    return;
  }
  const { abi } = makeEngine(t, loaded.exports);
  assert.equal(abi.supportsStencils, false);
  assert.equal(abi.resolveSource("https://example.org/dem.tif"), 1);

  const ir = compileFormula("focal_mean(b0, 3)", { b0: 0 });
  assert.throws(
    () => abi.submit("nativeCamera", {
      bindings: [1, 0],
      bounds: [0, 0, 128, 128],
      width: 128,
      height: 128,
      ir,
    }),
    /empty|invalid|unsupported|IR/i,
  );
  // Engine remains healthy after rejection.
  assert.equal(abi.poll(1e6).code, POLL.idle);
});

test("stencils WASM capability, malformed IR rejection, and streamed numeric oracles across tile seams", async (t) => {
  const loaded = await loadWasm(STENCIL_WASM_CANDIDATES, true);
  assert.ok(
    loaded,
    "stencils-enabled WASM not found (build with `./scripts/build-wasm.sh target/wasm32-unknown-unknown/release/rg_stencils.wasm stencils`)",
  );
  const { exports: wasm } = loaded;
  const { abi, ptr } = makeEngine(t, wasm);
  assert.equal(wasm.rg_abi_version(), 6);
  assert.equal(abi.supportsStencils, true);
  assert.equal(abi.resolveSource("https://example.org/seam128.tif"), 1);

  // 1. Malformed spatial IR is rejected cleanly before supersession (using an isolated engine).
  {
    const { abi: probeAbi } = makeEngine(t, wasm);
    assert.equal(probeAbi.resolveSource("https://example.org/probe.tif"), 1);
    const qProbe = probeAbi.submit("probe", { sources: [1] });
    const malformedIrs = [
      new Uint8Array([0, 0, 99, 1, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0]), // bad version
      new Uint8Array([0, 0, 1, 0, 0]), // zero nodes inside envelope
      new Uint8Array([0, 0, 1, 1, 0, 15, 0, 0]), // truncated focal_mean
      new Uint8Array([0, 0, 1, 2, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 0, 15, 0, 0, 0, 0]), // radius=0
    ];
    for (const bad of malformedIrs) {
      assert.throws(() =>
        probeAbi.submit("nativeCamera", {
          bindings: [1, 0],
          bounds: [0, 0, 128, 128],
          width: 128,
          height: 128,
          ir: bad,
        }),
      );
    }
    assert.equal(probeAbi.poll(1e6).query, qProbe);
  }

  // 2. Build a 128×128 (four 64×64 tiles) EPSG:3857 Uint8 raster with nontrivial values
  //    so the 4-tile junction at (63..65, 63..65) exercises horizontal, vertical, and diagonal halos!
  const valAt = (x, y) => ((13 * x + 29 * y + 5 * x * y) % 240) + 10;
  const tiff = buildRegisteredTiff128(valAt, "u8", null);

  function runNativeCamera(ir) {
    const grid = new Float32Array(128 * 128);
    const valid = new Uint8Array(128 * 128);
    const qid = abi.submit("nativeCamera", {
      bindings: [1, 0],
      bounds: [0, 0, 128, 128],
      width: 128,
      height: 128,
      ir,
    });
    let strips = 0;
    for (let step = 0; step < 5000; step++) {
      const r = abi.poll(1e6);
      if (r.code === POLL.fetch) {
        const chunk = tiff.subarray(Number(r.offset), Number(r.offset + r.len));
        abi.fixtureRange(r, tiff.length);
        new Uint8Array(wasm.memory.buffer, ptr, chunk.length).set(chunk);
        assert.equal(wasm.rg_ingest_bytes(abi.handle, r.fetchId, ptr, chunk.length), 0);
        abi.fetchEnd(r.fetchId, true);
      } else if (r.code === POLL.strip) {
        strips++;
        const [, , , tx, ty, rowStart, rowCount, tileW] = r.desc;
        const fptr = abi.fragmentPtr(r.token);
        const words = new Uint32Array(wasm.memory.buffer, fptr, r.len / 4);
        for (let ly = 0; ly < rowCount; ly++) {
          const gy = ty * 64 + rowStart + ly;
          for (let lx = 0; lx < tileW; lx++) {
            const gx = tx * 64 + lx;
            const decoded = decodeR32ui(words[ly * tileW + lx]);
            if (decoded !== null) {
              grid[gy * 128 + gx] = decoded;
              valid[gy * 128 + gx] = 1;
            }
          }
        }
        abi.releaseFrag(r.token);
      } else if (r.code === POLL.done) {
        assert.equal(r.query, qid);
        assert.ok(strips > 0, "expected streamed native strips");
        return { grid, valid };
      } else if (r.code === POLL.failed) {
        assert.fail(`WASM query failed: ${r.message}`);
      }
    }
    assert.fail("nativeCamera stencil query stalled");
  }

  // Test across the 4-tile junction [60..68) × [60..68) against independent JS numeric oracles!
  // (a) focal_mean(b0, 3)
  {
    const { grid, valid } = runNativeCamera(compileFormula("focal_mean(b0, 3)", { b0: 0 }));
    for (let y = 60; y < 68; y++) {
      for (let x = 60; x < 68; x++) {
        assert.equal(valid[y * 128 + x], 1);
        let sum = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) sum += valAt(x + dx, y + dy);
        }
        const expected = Math.fround(sum / 9);
        assert.ok(
          Math.abs(grid[y * 128 + x] - expected) <= 1e-5,
          `focal_mean mismatch at (${x},${y}): got ${grid[y * 128 + x]}, expected ${expected}`,
        );
      }
    }
  }

  // (b) roughness(b0) = max - min over 3×3
  {
    const { grid, valid } = runNativeCamera(compileFormula("roughness(b0)", { b0: 0 }));
    for (let y = 60; y < 68; y++) {
      for (let x = 60; x < 68; x++) {
        assert.equal(valid[y * 128 + x], 1);
        let mn = Infinity, mx = -Infinity;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const v = valAt(x + dx, y + dy);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
          }
        }
        assert.equal(grid[y * 128 + x], mx - mn, `roughness mismatch at (${x},${y})`);
      }
    }
  }

  // (c) tri(b0) = sqrt(sum((neighbor - center)^2))
  {
    const { grid, valid } = runNativeCamera(compileFormula("tri(b0)", { b0: 0 }));
    for (let y = 60; y < 68; y++) {
      for (let x = 60; x < 68; x++) {
        assert.equal(valid[y * 128 + x], 1);
        const c = valAt(x, y);
        let sq = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const d = valAt(x + dx, y + dy) - c;
            sq += d * d;
          }
        }
        const expected = Math.fround(Math.sqrt(sq));
        assert.ok(
          Math.abs(grid[y * 128 + x] - expected) <= 1e-4,
          `tri mismatch at (${x},${y}): got ${grid[y * 128 + x]}, expected ${expected}`,
        );
      }
    }
  }

  // (d) Calibrated band: focal_mean(b0, 3) with scale=2, addOffset=10 -> (v + 10) * 2
  {
    const ir = compileFormula("focal_mean(b0, 3)", { b0: { idx: 0, scale: 2.0, addOffset: 10.0 } });
    const { grid, valid } = runNativeCamera(ir);
    for (let y = 62; y < 66; y++) {
      for (let x = 62; x < 66; x++) {
        assert.equal(valid[y * 128 + x], 1);
        let sum = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) sum += (valAt(x + dx, y + dy) + 10) * 2;
        }
        const expected = Math.fround(sum / 9);
        assert.ok(
          Math.abs(grid[y * 128 + x] - expected) <= 1e-4,
          `calibrated focal_mean mismatch at (${x},${y}): got ${grid[y * 128 + x]}, expected ${expected}`,
        );
      }
    }
  }

  // (e) Exact numeric JS oracles for lee(b0, 3, 4) and gamma_map(b0, 3, 4) across the 4-tile seam
  function windowMoments(cx, cy) {
    let sum = 0;
    const vals = [];
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const v = valAt(cx + dx, cy + dy);
        vals.push(v);
        sum += v;
      }
    }
    const mean = sum / vals.length;
    let varSum = 0;
    for (const v of vals) varSum += (v - mean) * (v - mean);
    return { mean, variance: varSum / vals.length };
  }
  function leeOracle(center, mean, variance, looks) {
    if (mean === 0 || variance <= 0) return mean;
    const cu2 = 1 / looks;
    const ci2 = variance / (mean * mean);
    if (ci2 <= cu2) return mean;
    const w = Math.max(0, Math.min(1, 1 - cu2 / ci2));
    return mean * (1 - w) + center * w;
  }
  function gammaMapOracle(center, mean, variance, looks) {
    if (mean <= 0 || variance <= 0) return mean;
    const cu2 = 1 / looks;
    const cmax2 = 2 * cu2;
    const ci2 = variance / (mean * mean);
    if (ci2 <= cu2) return mean;
    if (ci2 >= cmax2) return center;
    const alpha = (1 + cu2) / (ci2 - cu2);
    const b = alpha - looks - 1;
    const disc = b * b * mean * mean + 4 * alpha * looks * mean * center;
    if (disc < 0) return mean;
    return (b * mean + Math.sqrt(disc)) / (2 * alpha);
  }

  {
    const { grid, valid } = runNativeCamera(compileFormula("lee(b0, 3, 4)", { b0: 0 }));
    for (let y = 62; y < 66; y++) {
      for (let x = 62; x < 66; x++) {
        assert.equal(valid[y * 128 + x], 1, `lee invalid at (${x},${y})`);
        const { mean, variance } = windowMoments(x, y);
        const expected = Math.fround(leeOracle(valAt(x, y), mean, variance, 4));
        assert.ok(
          Math.abs(grid[y * 128 + x] - expected) <= 1e-4,
          `lee mismatch at (${x},${y}): got ${grid[y * 128 + x]}, expected ${expected}`,
        );
      }
    }
  }
  {
    const { grid, valid } = runNativeCamera(compileFormula("gamma_map(b0, 3, 4)", { b0: 0 }));
    for (let y = 62; y < 66; y++) {
      for (let x = 62; x < 66; x++) {
        assert.equal(valid[y * 128 + x], 1, `gamma_map invalid at (${x},${y})`);
        const { mean, variance } = windowMoments(x, y);
        const expected = Math.fround(gammaMapOracle(valAt(x, y), mean, variance, 4));
        assert.ok(
          Math.abs(grid[y * 128 + x] - expected) <= 1e-4,
          `gamma_map mismatch at (${x},${y}): got ${grid[y * 128 + x]}, expected ${expected}`,
        );
      }
    }
  }
  {
    const { grid, valid } = runNativeCamera(compileFormula("slope(b0)", { b0: 0 }));
    for (let y = 62; y < 66; y++) {
      for (let x = 62; x < 66; x++) {
        assert.equal(valid[y * 128 + x], 1, `slope invalid at (${x},${y})`);
        assert.ok(Number.isFinite(grid[y * 128 + x]), `slope non-finite at (${x},${y})`);
      }
    }
  }
});
