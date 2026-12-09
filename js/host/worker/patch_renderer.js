// Worker host: the legacy Screen Patches renderer, the fallback when native
// mesh rendering is unavailable. A dual-texture WebGL2 compositor (front = last
// completed frame, back = streaming frame, plus an arrival mask) with a 2D
// canvas fallback when WebGL2 itself is unavailable.

import { linkProgram, createTexture } from "../gl_native.js";

function computeBoundsXf(srcBounds, viewBounds) {
  const [fx0, fy0, fx1, fy1] = srcBounds;
  const [cx0, cy0, cx1, cy1] = viewBounds;
  const fw = fx1 - fx0;
  const fh = fy1 - fy0;
  return [(cx1 - cx0) / fw, (cy1 - cy0) / fh, (cx0 - fx0) / fw, (fy1 - cy1) / fh];
}

// Install the Screen Patches renderer on the worker runtime `rt`.
export function createPatchRenderer(rt) {
  rt.glProg = null;
  let uFrontXfLoc = null;
  let uBackXfLoc = null;
  let uHasFrontLoc = null;
  let uBackOnlyLoc = null;

  rt.frontTex = null;
  rt.backTex = null;
  rt.backMaskTex = null;
  rt.glTexW = 0;
  rt.glTexH = 0;
  let maskFillBuf = null; // reusable 0xFF buffer for marking arrived patches in backMaskTex

  rt.frontBounds = null; // [minX, minY, maxX, maxY]
  rt.backBounds = null;  // [minX, minY, maxX, maxY]
  rt.ctx2d = null;

  function initWebGL2(offscreen) {
    const ctx = offscreen.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
    });
    if (!ctx) return null;

    const vsSrc = `#version 300 es
    const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    out vec2 v_uv;
    void main() {
      vec2 p = POS[gl_VertexID];
      gl_Position = vec4(p, 0.0, 1.0);
      v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    }
  `;
    const fsSrc = `#version 300 es
    precision highp float;
    uniform sampler2D u_back;
    uniform sampler2D u_mask;
    uniform sampler2D u_front;
    uniform vec4 u_back_xf;    // (scaleX, scaleY, offsetX, offsetY) mapping cur UV -> back UV
    uniform vec4 u_front_xf;   // (scaleX, scaleY, offsetX, offsetY) mapping cur UV -> front UV
    uniform int u_has_front;
    uniform int u_back_only;
    in vec2 v_uv;
    out vec4 outColor;
    void main() {
      vec3 bg = vec3(0.043, 0.059, 0.090);
      if (u_back_only == 1) {
        vec4 c = texture(u_back, v_uv);
        outColor = vec4(mix(bg, c.rgb, c.a), 1.0);
        return;
      }
      vec2 buv = v_uv * u_back_xf.xy + u_back_xf.zw;
      bool inBack = buv.x >= 0.0 && buv.x <= 1.0 && buv.y >= 0.0 && buv.y <= 1.0;
      float arrived = inBack ? texture(u_mask, buv).r : 0.0;
      if (arrived > 0.5) {
        vec4 c = texture(u_back, buv);
        outColor = vec4(mix(bg, c.rgb, c.a), 1.0);
        return;
      }
      if (u_has_front == 1) {
        vec2 fuv = v_uv * u_front_xf.xy + u_front_xf.zw;
        if (fuv.x >= 0.0 && fuv.x <= 1.0 && fuv.y >= 0.0 && fuv.y <= 1.0) {
          vec4 fc = texture(u_front, fuv);
          outColor = vec4(mix(bg, fc.rgb, fc.a), 1.0);
          return;
        }
      }
      outColor = vec4(bg, 1.0);
    }
  `;

    const prog = linkProgram(ctx, vsSrc, fsSrc);
    ctx.useProgram(prog);
    ctx.uniform1i(ctx.getUniformLocation(prog, "u_back"), 0);
    ctx.uniform1i(ctx.getUniformLocation(prog, "u_mask"), 1);
    ctx.uniform1i(ctx.getUniformLocation(prog, "u_front"), 2);
    uBackXfLoc = ctx.getUniformLocation(prog, "u_back_xf");
    uFrontXfLoc = ctx.getUniformLocation(prog, "u_front_xf");
    uHasFrontLoc = ctx.getUniformLocation(prog, "u_has_front");
    uBackOnlyLoc = ctx.getUniformLocation(prog, "u_back_only");
    rt.glProg = prog;

    ctx.pixelStorei(ctx.UNPACK_ALIGNMENT, 1);
    ctx.pixelStorei(ctx.UNPACK_FLIP_Y_WEBGL, false);
    return ctx;
  }

  function createTex(format, width, height) {
    return createTexture(rt.gl, format, width, height);
  }

  function clearTex(tex) {
    const fb = rt.gl.createFramebuffer();
    if (!fb) return false;
    try {
      rt.gl.bindFramebuffer(rt.gl.FRAMEBUFFER, fb);
      rt.gl.framebufferTexture2D(rt.gl.FRAMEBUFFER, rt.gl.COLOR_ATTACHMENT0, rt.gl.TEXTURE_2D, tex, 0);
      const ok = rt.gl.checkFramebufferStatus(rt.gl.FRAMEBUFFER) === rt.gl.FRAMEBUFFER_COMPLETE;
      if (ok) {
        rt.gl.clearColor(0, 0, 0, 0);
        rt.gl.clear(rt.gl.COLOR_BUFFER_BIT);
      }
      return ok;
    } finally {
      rt.gl.bindFramebuffer(rt.gl.FRAMEBUFFER, null);
      rt.gl.deleteFramebuffer(fb);
    }
  }

  function releasePatchTextures() {
    for (const [texture, bpp] of [[rt.frontTex, 4], [rt.backTex, 4], [rt.backMaskTex, 1]]) {
      if (texture) {
        rt.gl.deleteTexture(texture);
        rt.ledger.account(-rt.glTexW * rt.glTexH * bpp);
      }
    }
    rt.frontTex = rt.backTex = rt.backMaskTex = null;
    rt.frontBounds = rt.backBounds = maskFillBuf = null;
    rt.glTexW = rt.glTexH = 0;
  }

  function ensureTextures(width, height, preserveFront, scalable) {
    if (rt.gl) {
      if (rt.byteCap < 17) throw Error("GPU budget cannot fit one Screen Patches pixel");
      const scale = rt.fitScale(width, height, rt.byteCap / 17);
      if (scale < 1 && !scalable) throw Error("Requested raster exceeds the GPU output budget");
      width = Math.max(1, Math.floor(width * scale));
      height = Math.max(1, Math.floor(height * scale));
      if (rt.glTexW !== width || rt.glTexH !== height) releasePatchTextures();
    }
    rt.resize(width, height);
    if (!rt.gl) {
      if (rt.ctx2d && !preserveFront) {
        rt.ctx2d.fillStyle = "#0b0f17";
        rt.ctx2d.fillRect(0, 0, width, height);
      }
      return;
    }
    rt.gl.viewport(0, 0, width, height);
    if (rt.glTexW !== width || rt.glTexH !== height || !rt.backTex || !rt.frontTex || !rt.backMaskTex) {
      rt.glTexW = width;
      rt.glTexH = height;
      try {
        rt.frontTex = createTex(rt.gl.RGBA8, width, height);
        rt.ledger.account(width * height * 4);
        rt.backTex = createTex(rt.gl.RGBA8, width, height);
        rt.ledger.account(width * height * 4);
        rt.backMaskTex = createTex(rt.gl.R8, width, height);
        rt.ledger.account(width * height);
        rt.frontBounds = null;
        if (!clearTex(rt.frontTex) || !clearTex(rt.backTex) || !clearTex(rt.backMaskTex)) {
          throw new Error(`WebGL2 texture allocation failed for ${width}x${height}`);
        }
      } catch (error) {
        releasePatchTextures();
        throw error;
      }
    } else {
      clearTex(rt.backTex);
      clearTex(rt.backMaskTex);
      if (!preserveFront) {
        rt.frontBounds = null;
      }
    }
  }

  function bindTextures() {
    rt.gl.activeTexture(rt.gl.TEXTURE0);
    rt.gl.bindTexture(rt.gl.TEXTURE_2D, rt.backTex);
    rt.gl.activeTexture(rt.gl.TEXTURE1);
    rt.gl.bindTexture(rt.gl.TEXTURE_2D, rt.backMaskTex);
    rt.gl.activeTexture(rt.gl.TEXTURE2);
    rt.gl.bindTexture(rt.gl.TEXTURE_2D, rt.frontTex);
  }

  function presentFrame(backOnly = false) {
    if (!rt.gl || rt.hidden || rt.contextState !== "active") return;
    rt.gl.useProgram(rt.glProg);
    rt.gl.bindVertexArray(null);
    rt.gl.viewport(0,0,rt.canvas.width,rt.canvas.height);
    bindTextures();
    rt.gl.uniform1i(uBackOnlyLoc, backOnly ? 1 : 0);
    if (!backOnly && rt.backBounds && rt.curBounds) {
      const [bsx, bsy, box, boy] = computeBoundsXf(rt.backBounds, rt.curBounds);
      rt.gl.uniform4f(uBackXfLoc, bsx, bsy, box, boy);
    } else {
      rt.gl.uniform4f(uBackXfLoc, 1, 1, 0, 0);
    }
    if (!backOnly && rt.frontBounds && rt.curBounds) {
      const [sx, sy, ox, oy] = computeBoundsXf(rt.frontBounds, rt.curBounds);
      rt.gl.uniform4f(uFrontXfLoc, sx, sy, ox, oy);
      rt.gl.uniform1i(uHasFrontLoc, 1);
    } else {
      rt.gl.uniform4f(uFrontXfLoc, 1, 1, 0, 0);
      rt.gl.uniform1i(uHasFrontLoc, 0);
    }
    rt.gl.drawArrays(rt.gl.TRIANGLES, 0, 3);
  }

  function uploadFragment(x, y, w, h, ptr, len) {
    if (len !== w * h * 4) return;
    if (rt.gl) {
      rt.gl.activeTexture(rt.gl.TEXTURE0);
      rt.gl.bindTexture(rt.gl.TEXTURE_2D, rt.backTex);
      rt.gl.texSubImage2D(
        rt.gl.TEXTURE_2D,
        0,
        x,
        y,
        w,
        h,
        rt.gl.RGBA,
        rt.gl.UNSIGNED_BYTE,
        new Uint8Array(rt.memory.buffer, ptr, len),
      );
      // Mark arrived patch in backMaskTex so arriving alpha=0 nodata overrides stale frontTex.
      const maskLen = w * h;
      if (!maskFillBuf || maskFillBuf.byteLength < maskLen) {
        maskFillBuf = new Uint8Array(Math.max(maskLen, 64 * 64));
        maskFillBuf.fill(255);
      }
      rt.gl.activeTexture(rt.gl.TEXTURE1);
      rt.gl.bindTexture(rt.gl.TEXTURE_2D, rt.backMaskTex);
      rt.gl.texSubImage2D(
        rt.gl.TEXTURE_2D,
        0,
        x,
        y,
        w,
        h,
        rt.gl.RED,
        rt.gl.UNSIGNED_BYTE,
        maskFillBuf.subarray(0, maskLen),
      );
    } else if (rt.ctx2d) {
      const pixels = new Uint8ClampedArray(len);
      pixels.set(new Uint8Array(rt.memory.buffer, ptr, len));
      rt.ctx2d.putImageData(new ImageData(pixels, w, h), x, y);
    }
  }

  Object.assign(rt, { presentFrame, releasePatchTextures, initWebGL2, createTex, ensureTextures, clearTex, uploadFragment });
}
