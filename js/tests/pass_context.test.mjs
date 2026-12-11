// Unit tests for PassContext and scoped WebGL2 state helpers (withUnpackState, withReadFbo, withDrawTarget).
// Run: node --test js/tests/pass_context.test.mjs

import { describe, test } from "node:test";
import assert from "node:assert/strict";
import { PassContext } from "../host/gl/pass_context.js";
import { withDrawTarget, withReadFbo, withUnpackState } from "../host/gl/gl_scope.js";
import { PagePool, poolGeometry } from "../host/gl/page_pool.js";

function makeTrackingGl() {
  const state = new Map([
    [0x0cf5, 4], // UNPACK_ALIGNMENT
    [0x0cf2, 0], // UNPACK_ROW_LENGTH
    [0x9240, false], // UNPACK_FLIP_Y_WEBGL
    [0x9241, false], // UNPACK_PREMULTIPLY_ALPHA_WEBGL
    [0x9243, 0x9244], // UNPACK_COLORSPACE_CONVERSION_WEBGL (BROWSER_DEFAULT_WEBGL)
    [0x0cf4, 0], // UNPACK_SKIP_PIXELS
    [0x0cf3, 0], // UNPACK_SKIP_ROWS
    [0x806e, 0], // UNPACK_IMAGE_HEIGHT
    [0x806d, 0], // UNPACK_SKIP_IMAGES
    [0x88ef, null], // PIXEL_UNPACK_BUFFER_BINDING
    [0x8ca6, null], // DRAW_FRAMEBUFFER_BINDING
    [0x8caa, null], // READ_FRAMEBUFFER_BINDING
  ]);
  let currentProgram = null;
  const programUniforms = new Map();
  const log = [];
  const gl = {
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_ROW_LENGTH: 0x0cf2,
    UNPACK_FLIP_Y_WEBGL: 0x9240,
    UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241,
    UNPACK_COLORSPACE_CONVERSION_WEBGL: 0x9243,
    UNPACK_SKIP_PIXELS: 0x0cf4,
    UNPACK_SKIP_ROWS: 0x0cf3,
    UNPACK_IMAGE_HEIGHT: 0x806e,
    UNPACK_SKIP_IMAGES: 0x806d,
    NONE: 0,
    PIXEL_UNPACK_BUFFER: 0x88ec,
    PIXEL_UNPACK_BUFFER_BINDING: 0x88ef,
    DRAW_FRAMEBUFFER: 0x8ca9,
    DRAW_FRAMEBUFFER_BINDING: 0x8ca6,
    READ_FRAMEBUFFER: 0x8ca8,
    READ_FRAMEBUFFER_BINDING: 0x8caa,
    COLOR_ATTACHMENT0: 0x8ce0,
    TEXTURE_2D: 0x0de1,
    TEXTURE_2D_ARRAY: 0x8c1a,
    TEXTURE0: 0x84c0,
    RGBA: 0x1908,
    RED_INTEGER: 0x8d94,
    UNSIGNED_BYTE: 0x1401,
    UNSIGNED_INT: 0x1405,
    R32UI: 0x8236,
    NEAREST: 0x2600,
    CLAMP_TO_EDGE: 0x812f,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    OUT_OF_MEMORY: 0x0505,
    log,
    state,
    programUniforms,
    get currentProgram() { return currentProgram; },
    getParameter(pname) {
      log.push(["getParameter", pname]);
      return state.get(pname);
    },
    pixelStorei(pname, val) {
      log.push(["pixelStorei", pname, val]);
      state.set(pname, val);
    },
    bindBuffer(target, buf) {
      log.push(["bindBuffer", target, buf]);
      if (target === gl.PIXEL_UNPACK_BUFFER) state.set(gl.PIXEL_UNPACK_BUFFER_BINDING, buf);
    },
    bindFramebuffer(target, fbo) {
      log.push(["bindFramebuffer", target, fbo]);
      if (target === gl.DRAW_FRAMEBUFFER) state.set(gl.DRAW_FRAMEBUFFER_BINDING, fbo);
      if (target === gl.READ_FRAMEBUFFER) state.set(gl.READ_FRAMEBUFFER_BINDING, fbo);
    },
    framebufferTexture2D(target, attachment, texTarget, tex, level) {
      log.push(["framebufferTexture2D", target, attachment, texTarget, tex, level]);
    },
    framebufferTextureLayer(target, attachment, tex, level, layer) {
      log.push(["framebufferTextureLayer", target, attachment, tex, level, layer]);
    },
    useProgram(p) {
      log.push(["useProgram", p]);
      currentProgram = p;
      if (!programUniforms.has(p)) programUniforms.set(p, new Map());
    },
    uniform2f(loc, a, b) {
      log.push(["uniform2f", currentProgram, loc, a, b]);
      programUniforms.get(currentProgram).set(loc, [a, b]);
    },
    uniform3f(loc, a, b, c) {
      log.push(["uniform3f", currentProgram, loc, a, b, c]);
      programUniforms.get(currentProgram).set(loc, [a, b, c]);
    },
    uniform4f(loc, a, b, c, d) {
      log.push(["uniform4f", currentProgram, loc, a, b, c, d]);
      programUniforms.get(currentProgram).set(loc, [a, b, c, d]);
    },
    uniform1f(loc, a) {
      log.push(["uniform1f", currentProgram, loc, a]);
      programUniforms.get(currentProgram).set(loc, a);
    },
    uniformMatrix4fv(loc, transpose, mat) {
      log.push(["uniformMatrix4fv", currentProgram, loc, Array.from(mat)]);
      programUniforms.get(currentProgram).set(loc, Array.from(mat));
    },
    createTexture() { return { kind: "tex" }; },
    deleteTexture() {},
    activeTexture() {},
    bindTexture() {},
    texParameteri() {},
    texStorage2D() {},
    texStorage3D() {},
    texSubImage3D() {},
    getError() { return 0; },
  };
  return gl;
}

describe("PassContext", () => {
  test("switches heterogeneous RawPass programs across wrapped PanCache ring pieces without stale u_viewport or redundant gl.useProgram calls", () => {
    const gl = makeTrackingGl();
    const ctx = new PassContext(gl);

    const passA = Object.freeze({ p: "progA", u_scale: "A.u_scale", u_viewport: "A.u_viewport" });
    const passB = Object.freeze({ p: "progB", u_scale: "B.u_scale", u_viewport: "B.u_viewport" });

    // Simulate a wrapped PanCache frame with 3 ring pieces and 2 heterogeneous RawPass scenes per piece.
    const pieces = [
      [100, 50, 256, 256],
      [-156, 50, 256, 256],
      [-156, -206, 256, 256],
    ];
    const observedDraws = [];

    ctx.beginFrame({ scale: [0.01, 0.02] });
    assert.equal(ctx.usePass(passA), true);
    // Calling usePass with the already-active pass must not re-call gl.useProgram.
    assert.equal(ctx.usePass(passA), false);

    for (const [px, py, w, h] of pieces) {
      ctx.setViewport(px, py, w, h);

      // Scene 0 uses passA, Scene 1 uses passB, Scene 2 also uses passB (no switch!).
      for (const [sceneIdx, pass] of [[0, passA], [1, passB], [2, passB]]) {
        ctx.usePass(pass);
        const vp = gl.programUniforms.get(pass.p).get(pass.u_viewport);
        const sc = gl.programUniforms.get(pass.p).get(pass.u_scale);
        observedDraws.push({ sceneIdx, prog: gl.currentProgram, vp, sc, expectedVp: [px, py, w, h] });
      }
    }
    ctx.endFrame();
    assert.equal(ctx.activePass, null);

    // Every single draw saw the exact ring piece viewport and frame scale — never stale!
    for (const draw of observedDraws) {
      assert.deepEqual(draw.vp, draw.expectedVp, `stale u_viewport for ${draw.prog} scene ${draw.sceneIdx}`);
      assert.deepEqual(draw.sc, [0.01, 0.02]);
    }

    // No consecutive redundant gl.useProgram calls within the frame.
    const useCalls = gl.log.filter(([op]) => op === "useProgram").map(([, p]) => p);
    for (let i = 1; i < useCalls.length; i++) {
      assert.notEqual(useCalls[i], useCalls[i - 1], `redundant useProgram(${useCalls[i]}) at index ${i}`);
    }
    // Piece 0: initial A -> B (1 switch); Piece 1: B -> A -> B (2 switches); Piece 2: B -> A -> B (2 switches) = 6 total useProgram calls.
    assert.deepEqual(useCalls, ["progA", "progB", "progA", "progB", "progA", "progB"]);

    // u_scale was uploaded exactly once per program (not re-uploaded on every piece switch).
    const scaleCallsA = gl.log.filter(([op, p, loc]) => op === "uniform2f" && p === "progA" && loc === "A.u_scale");
    const scaleCallsB = gl.log.filter(([op, p, loc]) => op === "uniform2f" && p === "progB" && loc === "B.u_scale");
    assert.equal(scaleCallsA.length, 1);
    assert.equal(scaleCallsB.length, 1);

    // Pass objects were frozen — proving PassContext never mutates expando properties onto pass!
    assert.equal(Object.keys(passA).length, 3);
    assert.equal(Object.keys(passB).length, 3);
  });

  test("endFrame resets activePass so next frame re-binds even if same pass is used first", () => {
    const gl = makeTrackingGl();
    const ctx = new PassContext(gl);
    const pass = Object.freeze({
      p: "progM",
      u_matrix: "M.u_matrix",
      u_opacity: "M.u_opacity",
      u_hillshade: "M.u_hillshade",
      u_light: "M.u_light",
      u_clip_box: "M.u_clip_box",
    });

    const mat = new Float32Array(16).fill(1);
    ctx.beginFrame({
      matrix: mat,
      opacity: 0.75,
      hillshade: [0.5, 1.5, 1, 0],
      light: [0, 0, 1],
      clipBox: [-1, -1, 1, 1],
    });
    assert.equal(ctx.usePass(pass), true);
    ctx.endFrame();

    // External caller mutates current GL program between frames.
    gl.useProgram("externalProgram");

    ctx.beginFrame({ matrix: mat, opacity: 0.75 });
    assert.equal(ctx.usePass(pass), true);
    assert.equal(gl.currentProgram, "progM");
    // Unchanged uniforms were not redundantly re-uploaded.
    assert.equal(gl.log.filter(([op]) => op === "uniformMatrix4fv").length, 1);
    assert.equal(gl.log.filter(([op]) => op === "uniform1f").length, 1);
    ctx.endFrame();
  });
});

describe("Scoped GL State Helpers", () => {
  test("withUnpackState restores all pixel-store and PBO bindings even when fn throws", () => {
    const gl = makeTrackingGl();
    const priorPbo = { id: "callerPbo" };
    gl.state.set(gl.UNPACK_ALIGNMENT, 8);
    gl.state.set(gl.UNPACK_ROW_LENGTH, 128);
    gl.state.set(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.state.set(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.state.set(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, 0x9244);
    gl.state.set(gl.UNPACK_SKIP_PIXELS, 4);
    gl.state.set(gl.UNPACK_SKIP_ROWS, 8);
    gl.state.set(gl.UNPACK_IMAGE_HEIGHT, 64);
    gl.state.set(gl.UNPACK_SKIP_IMAGES, 2);
    gl.state.set(gl.PIXEL_UNPACK_BUFFER_BINDING, priorPbo);

    assert.throws(() => {
      withUnpackState(gl, {
        alignment: 1,
        rowLength: 0,
        flipY: false,
        premultiplyAlpha: false,
        colorspace: gl.NONE,
        skipPixels: 0,
        skipRows: 0,
        imageHeight: 0,
        skipImages: 0,
        unpackBuffer: null,
      }, () => {
        // Inside fn, all overrides are active.
        assert.equal(gl.state.get(gl.UNPACK_ALIGNMENT), 1);
        assert.equal(gl.state.get(gl.UNPACK_ROW_LENGTH), 0);
        assert.equal(gl.state.get(gl.UNPACK_FLIP_Y_WEBGL), false);
        assert.equal(gl.state.get(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL), false);
        assert.equal(gl.state.get(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL), gl.NONE);
        assert.equal(gl.state.get(gl.UNPACK_SKIP_PIXELS), 0);
        assert.equal(gl.state.get(gl.UNPACK_SKIP_ROWS), 0);
        assert.equal(gl.state.get(gl.UNPACK_IMAGE_HEIGHT), 0);
        assert.equal(gl.state.get(gl.UNPACK_SKIP_IMAGES), 0);
        assert.equal(gl.state.get(gl.PIXEL_UNPACK_BUFFER_BINDING), null);
        throw new Error("simulated upload failure");
      });
    }, /simulated upload failure/);

    // Every single pixel-store parameter and PBO binding is deterministically restored.
    assert.equal(gl.state.get(gl.UNPACK_ALIGNMENT), 8);
    assert.equal(gl.state.get(gl.UNPACK_ROW_LENGTH), 128);
    assert.equal(gl.state.get(gl.UNPACK_FLIP_Y_WEBGL), true);
    assert.equal(gl.state.get(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL), true);
    assert.equal(gl.state.get(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL), 0x9244);
    assert.equal(gl.state.get(gl.UNPACK_SKIP_PIXELS), 4);
    assert.equal(gl.state.get(gl.UNPACK_SKIP_ROWS), 8);
    assert.equal(gl.state.get(gl.UNPACK_IMAGE_HEIGHT), 64);
    assert.equal(gl.state.get(gl.UNPACK_SKIP_IMAGES), 2);
    assert.equal(gl.state.get(gl.PIXEL_UNPACK_BUFFER_BINDING), priorPbo);
  });

  test("PagePool.upload preserves lazy-on-first-write optimization (zero GL queries when all segments skipped)", () => {
    const gl = makeTrackingGl();
    const pool = new PagePool(gl, () => {});
    pool.create(poolGeometry([1, 4, 1, 2, 1]));
    pool.setScene(0, [{ ifd: 0, dims: [32, 32], tile: [16, 16], window: 0 }]);
    // Do NOT map any page: every segment in the strip is unmapped and skipped.
    gl.log.length = 0;

    const wrote = pool.upload(0, 0, 0, 0, 16, 16, 16, new Uint32Array(16 * 16), 0);
    assert.equal(wrote, false);
    assert.equal(gl.log.length, 0, "skipped strip must perform zero GL queries or state calls");
  });

  test("withReadFbo and withDrawTarget restore bindings even when fn throws", () => {
    const gl = makeTrackingGl();
    const priorRead = { id: "priorRead" };
    const priorDraw = { id: "priorDraw" };
    const tempRead = { id: "tempRead" };
    const tempDraw = { id: "tempDraw" };
    const tex = { id: "texArray" };
    gl.state.set(gl.READ_FRAMEBUFFER_BINDING, priorRead);
    gl.state.set(gl.DRAW_FRAMEBUFFER_BINDING, priorDraw);

    assert.throws(() => {
      withReadFbo(gl, tempRead, gl.TEXTURE_2D_ARRAY, tex, 3, () => {
        assert.equal(gl.state.get(gl.READ_FRAMEBUFFER_BINDING), tempRead);
        throw new Error("read boom");
      });
    }, /read boom/);
    assert.equal(gl.state.get(gl.READ_FRAMEBUFFER_BINDING), priorRead);
    assert.ok(gl.log.some(([op, , , t, , layer]) => op === "framebufferTextureLayer" && t === tex && layer === 3));

    assert.throws(() => {
      withDrawTarget(gl, tempDraw, () => {
        assert.equal(gl.state.get(gl.DRAW_FRAMEBUFFER_BINDING), tempDraw);
        throw new Error("draw boom");
      });
    }, /draw boom/);
    assert.equal(gl.state.get(gl.DRAW_FRAMEBUFFER_BINDING), priorDraw);
  });
});
