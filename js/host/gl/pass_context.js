// Explicit WebGL2 active-pass state machine for paged, raw, stack, and overlay rendering.
//
// Owns the currently bound program (`activePass`), the active frame's shared uniforms
// (`frameUniforms`), and per-pass last-uploaded uniform values in a WeakMap (avoiding
// expando mutations on pass objects).

function sameVec(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false;
  return true;
}

export class PassContext {
  constructor(gl) {
    this.gl = gl;
    this.activePass = null;
    this.frameUniforms = {
      scale: null,
      viewport: null,
      matrix: null,
      opacity: undefined,
      hillshade: null,
      light: null,
      clipBox: null,
    };
    this._passState = new WeakMap();
  }

  /** Per-pass cached uniform state stored inside PassContext (never on `pass`). */
  stateFor(pass) {
    let s = this._passState.get(pass);
    if (!s) {
      s = {
        scale: null,
        viewport: null,
        matrix: null,
        opacity: undefined,
        hillshade: null,
        light: null,
        clipBox: null,
        sceneVersion: undefined,
        style: null,
        levelUniforms: null,
      };
      this._passState.set(pass, s);
    }
    return s;
  }

  /** Start a frame (or pass group) with fresh shared frame uniforms and no bound pass. */
  beginFrame(frameUniforms = {}) {
    this.activePass = null;
    this.frameUniforms = {
      outputMode: frameUniforms.sampleGrid ? 1 : frameUniforms.packScalar ? 2 : 0,
      scale: frameUniforms.scale ? [frameUniforms.scale[0], frameUniforms.scale[1]] : null,
      viewport: frameUniforms.viewport
        ? [frameUniforms.viewport[0], frameUniforms.viewport[1], frameUniforms.viewport[2], frameUniforms.viewport[3]]
        : null,
      matrix: frameUniforms.matrix ?? null,
      opacity: frameUniforms.opacity,
      hillshade: frameUniforms.hillshade ? [...frameUniforms.hillshade] : null,
      light: frameUniforms.light ? [frameUniforms.light[0], frameUniforms.light[1], frameUniforms.light[2]] : null,
      clipBox: frameUniforms.clipBox ? [...frameUniforms.clipBox] : null,
    };
    return this;
  }

  /**
   * Switch `gl.useProgram(pass.p)` only on transition and lazily sync any dirty frame
   * uniforms for `pass`. Returns true if a program transition occurred.
   */
  usePass(pass, opts = null) {
    if (!pass) return false;
    const switched = pass !== this.activePass;
    if (switched) {
      this.activePass = pass;
      this.gl.useProgram(pass.p);
    }
    this._syncUniforms(pass, opts);
    return switched;
  }

  /**
   * Update the frame viewport uniform and sync it immediately to `this.activePass`
   * (if one is bound). Switching programs mid-frame automatically syncs the new pass
   * to this viewport on `usePass`.
   */
  setViewport(x, y, w, h) {
    const vp = [x, y, w, h];
    this.frameUniforms.viewport = vp;
    if (this.activePass) this._syncViewport(this.activePass, vp);
  }

  /** End the frame and clear `activePass` so external GL program changes never drift. */
  endFrame() {
    this.activePass = null;
  }

  _syncViewport(pass, vp) {
    if (pass.u_viewport == null) return;
    const state = this.stateFor(pass);
    if (sameVec(state.viewport, vp)) return;
    state.viewport = [vp[0], vp[1], vp[2], vp[3]];
    this.gl.uniform4f(pass.u_viewport, vp[0], vp[1], vp[2], vp[3]);
  }

  _syncUniforms(pass, opts) {
    const gl = this.gl;
    const state = this.stateFor(pass);
    const u = this.frameUniforms;

    if (pass.u_output_mode != null && state.outputMode !== u.outputMode) {
      state.outputMode = u.outputMode;
      gl.uniform1i(pass.u_output_mode, u.outputMode);
    }
    const scale = opts?.scale ?? u.scale;
    if (scale && pass.u_scale != null && !sameVec(state.scale, scale)) {
      state.scale = [scale[0], scale[1]];
      gl.uniform2f(pass.u_scale, scale[0], scale[1]);
    }

    const viewport = opts?.viewport ?? u.viewport;
    if (viewport) this._syncViewport(pass, viewport);

    const matrix = opts?.matrix ?? u.matrix;
    if (matrix && pass.u_matrix != null && !sameVec(state.matrix, matrix)) {
      state.matrix = Float32Array.from(matrix);
      gl.uniformMatrix4fv(pass.u_matrix, false, matrix);
    }

    const opacity = opts?.opacity !== undefined ? opts.opacity : u.opacity;
    if (opacity !== undefined && pass.u_opacity != null && !Object.is(state.opacity, opacity)) {
      state.opacity = opacity;
      gl.uniform1f(pass.u_opacity, opacity);
    }

    const hillshade = opts?.hillshade ?? u.hillshade;
    if (hillshade && pass.u_hillshade != null && !sameVec(state.hillshade, hillshade)) {
      state.hillshade = [hillshade[0], hillshade[1], hillshade[2], hillshade[3] ?? 0];
      gl.uniform4f(pass.u_hillshade, state.hillshade[0], state.hillshade[1], state.hillshade[2], state.hillshade[3]);
    }

    const light = opts?.light ?? u.light;
    if (light && pass.u_light != null && !sameVec(state.light, light)) {
      state.light = [light[0], light[1], light[2]];
      gl.uniform3f(pass.u_light, light[0], light[1], light[2]);
    }

    const clipBox = opts?.clipBox ?? u.clipBox;
    if (clipBox && pass.u_clip_box != null && !sameVec(state.clipBox, clipBox)) {
      state.clipBox = [clipBox[0], clipBox[1], clipBox[2], clipBox[3]];
      gl.uniform4f(pass.u_clip_box, clipBox[0], clipBox[1], clipBox[2], clipBox[3]);
    }
  }
}
