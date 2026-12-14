// Scoped WebGL2 state helpers: deterministic save/restore in `try/finally`.

const UNPACK_PNAME = [
  ["alignment", "UNPACK_ALIGNMENT"],
  ["rowLength", "UNPACK_ROW_LENGTH"],
  ["flipY", "UNPACK_FLIP_Y_WEBGL"],
  ["premultiplyAlpha", "UNPACK_PREMULTIPLY_ALPHA_WEBGL"],
  ["colorspace", "UNPACK_COLORSPACE_CONVERSION_WEBGL"],
  ["skipPixels", "UNPACK_SKIP_PIXELS"],
  ["skipRows", "UNPACK_SKIP_ROWS"],
  ["imageHeight", "UNPACK_IMAGE_HEIGHT"],
  ["skipImages", "UNPACK_SKIP_IMAGES"],
];

/**
 * Temporarily apply pixel-store unpack parameters and/or `PIXEL_UNPACK_BUFFER` binding
 * for the duration of `fn`, restoring every modified parameter in `finally`.
 * Only keys present (not `undefined`) in `state` are queried or mutated.
 */
export function withUnpackState(gl, state, fn) {
  const saved = [];
  for (const [key, pnameKey] of UNPACK_PNAME) {
    if (!Object.hasOwn(state, key)) continue;
    const value = state[key];
    const pname = gl[pnameKey];
    if (pname === undefined) continue;
    const prior = gl.getParameter(pname);
    if (prior === value) continue;
    if (prior !== undefined && prior !== null) {
      saved.push([pname, prior]);
      gl.pixelStorei(pname, value);
    } else if (key !== "alignment") {
      saved.push([pname, typeof value === "boolean" ? false : 0]);
      gl.pixelStorei(pname, value);
    }
  }
  const managePbo = Object.hasOwn(state, "unpackBuffer") && gl.PIXEL_UNPACK_BUFFER !== undefined;
  let priorPbo = null;
  let changedPbo = false;
  if (managePbo) {
    priorPbo = gl.getParameter(gl.PIXEL_UNPACK_BUFFER_BINDING) ?? null;
    if (priorPbo !== state.unpackBuffer) {
      gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, state.unpackBuffer);
      changedPbo = true;
    }
  }
  try {
    return fn();
  } finally {
    for (let i = saved.length - 1; i >= 0; i--) gl.pixelStorei(saved[i][0], saved[i][1]);
    if (changedPbo) gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, priorPbo);
  }
}

const PACK_PNAME = [
  ["alignment", "PACK_ALIGNMENT"],
  ["rowLength", "PACK_ROW_LENGTH"],
  ["skipPixels", "PACK_SKIP_PIXELS"],
  ["skipRows", "PACK_SKIP_ROWS"],
];

/**
 * The pack-side twin of `withUnpackState`: apply the `PACK_*` parameters and/or the
 * `PIXEL_PACK_BUFFER` binding (`packBuffer`) named in `state` for `fn`, restoring each
 * one that changed in `finally`. Keys absent from `state` are neither queried nor touched.
 */
export function withPackState(gl, state, fn) {
  const changes = [];
  for (const [key, pnameKey] of PACK_PNAME) {
    if (!Object.hasOwn(state, key)) continue;
    const pname = gl[pnameKey];
    if (pname === undefined) continue;
    const prior = gl.getParameter(pname);
    if (prior === state[key]) continue;
    changes.push([pname, prior ?? (key === "alignment" ? 4 : 0), state[key]]);
  }
  const manageBuffer = Object.hasOwn(state, "packBuffer") && gl.PIXEL_PACK_BUFFER !== undefined;
  const priorBuffer = manageBuffer ? (gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING) ?? null) : null;
  const changeBuffer = manageBuffer && priorBuffer !== state.packBuffer;
  const applied = [];
  let boundBuffer = false;
  try {
    for (const [pname, prior, next] of changes) {
      gl.pixelStorei(pname, next);
      applied.push([pname, prior]);
    }
    if (changeBuffer) {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, state.packBuffer);
      boundBuffer = true;
    }
    return fn();
  } finally {
    if (boundBuffer) gl.bindBuffer(gl.PIXEL_PACK_BUFFER, priorBuffer);
    for (let i = applied.length - 1; i >= 0; i--) gl.pixelStorei(applied[i][0], applied[i][1]);
  }
}

/**
 * Bind `fbo` to `READ_FRAMEBUFFER` (optionally attaching `tex` at `target`/`layer`),
 * run `fn`, and restore the prior `READ_FRAMEBUFFER_BINDING` in `finally`.
 * Supports shorthand `withReadFbo(gl, fbo, fn)` when attachment is done inside `fn`.
 */
export function withReadFbo(gl, fbo, target, tex, layer, fn) {
  if (typeof target === "function") {
    fn = target;
    target = tex = layer = null;
  }
  const prior = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING);
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fbo);
  try {
    if (tex != null) {
      if (target === gl.TEXTURE_2D_ARRAY) {
        gl.framebufferTextureLayer(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tex, 0, layer);
      } else {
        gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, target, tex, 0);
      }
    }
    return fn();
  } finally {
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, prior);
  }
}

/**
 * Bind `fbo` to `DRAW_FRAMEBUFFER`, run `fn`, and restore `restoreFbo` in `finally`.
 * Supports shorthand `withDrawTarget(gl, fbo, fn)` to snapshot and restore the current binding.
 */
export function withDrawTarget(gl, fbo, restoreFbo, fn) {
  if (typeof restoreFbo === "function") {
    fn = restoreFbo;
    restoreFbo = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING) ?? null;
  }
  gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, fbo);
  try {
    return fn();
  } finally {
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, restoreFbo);
  }
}
