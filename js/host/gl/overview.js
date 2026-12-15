// Standalone only. The only GL work allowed to advance the claim mask is a
// completed Rust batch. Partial uploads draw only to the display.
import { overviewBytes } from "../../stac/admission.js";
import { withDrawTarget, withReadFbo, withPackState } from "./gl_scope.js";
import { drawGrid, sampleSize } from "./viewport_stats.js";
import { BG, COLOR_LOOKUP_GLSL, SCALAR_STYLE_GLSL, program } from "./programs.js";
import { TAP_LEVELS } from "../quality.js";
import { drawnCopy, overviewView } from "./coverage.js";

// Check the image separately before entering this scope. A lost context
// invalidates both targets, but other sample errors need only disable the grid.
function optionalSample(gl, build, work) {
  if (build.sampleCancelled || build.sampleError) return;
  try {
    work();
    if (gl.isContextLost() || gl.getError() !== gl.NO_ERROR) throw Error("Overview sample failed");
  } catch (error) {
    if (gl.isContextLost()) throw error;
    gl.getError();
    build.sampleError = error;
  }
}

// The preview and accumulation passes also use unit 1 for page tables.
function withOverviewState(gl, work) {
  const mask = gl.getParameter(gl.COLOR_WRITEMASK);
  const active = gl.getParameter(gl.ACTIVE_TEXTURE);
  gl.activeTexture(gl.TEXTURE1);
  const binding = gl.getParameter(gl.TEXTURE_BINDING_2D);
  try {
    gl.activeTexture(gl.TEXTURE0);
    gl.colorMask(true, true, true, true);
    return work();
  } finally {
    if (mask) gl.colorMask(...mask);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, binding);
    gl.activeTexture(active);
  }
}

// NativeRenderer.style replaces lutCopy on byte changes and never mutates it.
function scalarStyle(renderer) {
  return { ramp: [...renderer.ramp], discrete: renderer.discrete, lutBytes: renderer.lutCopy };
}

export class Overview {
  beginOverview(query, bounds, width, height, sampled = false) {
    if (this.disposed || this.installing || this.gl.isContextLost()) throw Error("Overview renderer unavailable");
    this.cancelOverview();
    this.releasePaged();
    this.releasePan("overview");
    this.releaseDirectClaimTarget();
    this.releaseViewportComposite();
    // A compatible edit to the new build can diverge from the retained LUT
    // even if the two palettes match when Rust starts planning scratch.
    const reserve = this.publishedLut ? 0 : this.publishedOverview?.style?.lutBytes.byteLength ?? 0;
    if (this.publishedOverview && this.gpuBytes + reserve + overviewBytes(width, height, sampled) > this.byteCap) {
      this.releasePublishedOverview();
    }
    const gl = this.gl;
    return withOverviewState(gl, () => this.allocateOverview(query, bounds, width, height, sampled));
  }

  allocateOverview(query, bounds, width, height, sampled) {
    const gl = this.gl;
    if (this.publishedOverview?.style) this.ensurePublishedLut();
    const build = (this.overview = { query, bounds: [...bounds], width, height, seq: 1 });
    try {
      const target = (build.image = this.createClaimTarget(width, height));
      if (!target) throw Error("Overview exceeds GPU budget");
      target.scalar = !this.isRgba;
      withDrawTarget(gl, target.fbo, () => {
        gl.disable(gl.SCISSOR_TEST);
        gl.stencilMask(0xff);
        gl.clearStencil(0);
        // 0xffffffff is unclaimed. Every byte of a valid zero is zero.
        if (target.scalar) gl.clearColor(1, 1, 1, 1);
        else gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
      });
    } catch (error) {
      this.cancelOverview();
      throw error;
    }
    if (sampled) {
      optionalSample(gl, build, () => {
        const [w, h] = sampleSize(width, height, this.byteCap - this.gpuBytes);
        const target = (build.sample = this.createClaimTarget(w, h));
        if (!target) throw Error("Overview sample exceeds GPU budget");
        withDrawTarget(gl, target.fbo, () => {
          gl.disable(gl.SCISSOR_TEST);
          gl.stencilMask(0xff);
          gl.clearStencil(0);
          // All ones encodes NaN outside the sample footprint.
          gl.clearColor(1, 1, 1, 1);
          gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
        });
      });
      if (build.sampleError && build.sample) {
        this.destroyClaimTarget(build.sample);
    if (this.publishedLut && !this.publishedLutBytes) this.releasePublishedLut();
        build.sample = null;
      }
    }
  }

  compositeOverview(query, seq, last) {
    const gl = this.gl,
      build = this.overview;
    if (
      !build ||
      build.complete ||
      query !== build.query ||
      seq !== build.seq ||
      this.installing ||
      !this.pagedView ||
      !this.mosaicClaims ||
      gl.isContextLost()
    )
      throw Error("Invalid overview batch");
    const { image, bounds, width, height, sample } = build;
    this.rawPass?.beginFrame();
    // Accumulated pixels survive idle quality recovery. Only previews may adapt.
    const liveTaps = this.maxTaps;
    const dither = image.scalar && gl.isEnabled(gl.DITHER);
    try {
      this.maxTaps = TAP_LEVELS[0];
      if (image.scalar) gl.disable(gl.DITHER);
      withOverviewState(gl, () => {
        withDrawTarget(gl, image.fbo, () =>
          this.drawDirect(bounds, width, height, false, performance.now(), true, { accumulate: true, packScalar: image.scalar }),
        );
        if (gl.isContextLost() || gl.getError() !== gl.NO_ERROR) throw Error("Overview batch draw failed");
        if (sample && this.drawsPaged) {
          optionalSample(gl, build, () =>
            withDrawTarget(gl, sample.fbo, () => drawGrid(this, bounds, sample.width, sample.height, true)),
          );
        }
      });
    } finally {
      if (dither) gl.enable(gl.DITHER);
      this.maxTaps = liveTaps;
    }
    this.releasePaged();
    build.seq++;
    build.complete = last;
  }

  publishOverview(query, onSampleError) {
    const build = this.overview,
      gl = this.gl;
    if (!build || build.query !== query || !build.complete || this.pagedView || gl.isContextLost()) {
      throw Error("Stale overview publication");
    }
    const { image, bounds, width, height, sample } = build;
    let grid = null;
    if (sample) {
      optionalSample(gl, build, () => {
        const { width: w, height: h } = sample;
        const bytes = new Uint8Array(w * h * 4);
        withReadFbo(gl, sample.fbo, () =>
          withPackState(gl, { packBuffer: null, alignment: 4, rowLength: 0, skipRows: 0, skipPixels: 0 }, () =>
            gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, bytes),
          ),
        );
        grid = { bounds, width: w, height: h, bytes };
      });
      if (build.sampleError && !build.sampleCancelled) {
        grid = null;
        onSampleError?.(build.sampleError);
      }
    }
    this.releasePublishedOverview();
    this.publishedOverview = {
      bounds, width, height, tex: image.tex, bytes: width * height * 4,
      scalar: image.scalar, signature: build.signature,
      style: image.scalar ? scalarStyle(this) : null,
    };
    image.tex = null;
    image.bytes -= width * height * 4;
    this.cancelOverview();
    return grid;
  }

  cancelOverview() {
    const build = this.overview;
    if (!build) return;
    this.overview = null;
    this.releasePaged();
    this.destroyClaimTarget(build.image);
    this.destroyClaimTarget(build.sample);
    if (this.publishedLut && !this.publishedLutBytes) this.releasePublishedLut();
  }

  restylePublishedOverview() {
    if (this.publishedOverview?.scalar && !this.overview) this.publishedOverview.style = scalarStyle(this);
  }

  ensurePublishedLut() {
    if (this.publishedLut) return;
    const size = this.publishedOverview.style.lutBytes.byteLength;
    if (this.gpuBytes + size > this.byteCap) throw Error("Overview LUT exceeds GPU budget");
    this.publishedLut = this.texture(this.gl.RGBA8, 256, 1);
    this.accountFixed(size);
  }

  releasePublishedLut() {
    if (!this.publishedLut) return;
    const size = this.publishedOverview.style.lutBytes.byteLength;
    this.gl.deleteTexture(this.publishedLut);
    this.publishedLut = this.publishedLutBytes = null;
    this.accountFixed(-size);
  }

  overviewLut(style) {
    const bytes = style?.lutBytes;
    if (!bytes || bytes === this.lutCopy) return this.lut;
    const gl = this.gl;
    this.ensurePublishedLut();
    const previous = this.publishedLutBytes;
    if (!previous || (previous !== bytes && bytes.some((v, i) => v !== previous[i]))) {
      gl.bindTexture(gl.TEXTURE_2D, this.publishedLut);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    }
    this.publishedLutBytes = bytes;
    return this.publishedLut;
  }

  releasePublishedOverview() {
    const image = this.publishedOverview;
    if (!image) return;
    this.releasePublishedLut();
    this.publishedOverview = null;
    this.gl.deleteTexture(image.tex);
    this.accountFixed(-image.bytes);
  }

  drawOverview(bounds, width, height, paint) {
    const { gl, publishedOverview, overview } = this;
    const caps = [gl.BLEND, gl.SCISSOR_TEST, gl.STENCIL_TEST, gl.DEPTH_TEST];
    const enabled = caps.map(cap => gl.isEnabled(cap));
    const viewport = gl.getParameter(gl.VIEWPORT);
    const scissor = gl.getParameter(gl.SCISSOR_BOX);
    const clearColor = gl.getParameter(gl.COLOR_CLEAR_VALUE);
    const blend = [gl.BLEND_SRC_RGB, gl.BLEND_DST_RGB, gl.BLEND_SRC_ALPHA, gl.BLEND_DST_ALPHA]
      .map(key => gl.getParameter(key));
    return withOverviewState(gl, () => withDrawTarget(gl, null, () => {
      try {
        gl.viewport(0, 0, width, height);
        for (const cap of caps) gl.disable(cap);
        gl.clearColor(...BG.slice(0, 3), 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        if (paint) {
          if (publishedOverview) this.drawOverviewImage(publishedOverview, publishedOverview.bounds, bounds);
          if (overview && !overview.complete && this.drawsPaged) {
            const clip = overviewView(overview.bounds, bounds);
            if (clip) {
              const shift = drawnCopy(overview.bounds, (bounds[0] + bounds[2]) / 2);
              clip[0] += shift;
              clip[2] += shift;
              this.drawDirect(bounds, width, height, false, performance.now(), true, { preview: true, clip });
            }
          }
          // Completed batches have priority over every fragment in the live batch.
          if (overview) this.drawOverviewImage(overview.image, overview.bounds, bounds);
        }
        if (gl.getError() !== gl.NO_ERROR) throw Error("Overview display failed");
        return this.finishFrame("direct", width * height, bounds, false, false);
      } finally {
        if (viewport) gl.viewport(...viewport);
        if (clearColor) gl.clearColor(...clearColor);
        if (scissor) gl.scissor(...scissor);
        gl.blendFuncSeparate(...blend);
        caps.forEach((cap, i) => enabled[i] ? gl.enable(cap) : gl.disable(cap));
      }
    }));
  }

  drawOverviewImage(image, [x0, y0, x1, y1], [l, b, r, t]) {
    const gl = this.gl;
    const copy = drawnCopy([x0, y0, x1, y1], (l + r) / 2);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const p = (this.overviewPass ??= program(
      gl,
      `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D u_image, u_lut;
uniform bool u_scalar, u_discrete;
uniform vec2 u_ramp;
uniform vec3 u_bg;
${COLOR_LOOKUP_GLSL}
in vec2 uv;
out vec4 color;
void main() {
  if (!u_scalar) { color = texture(u_image, uv); return; }
  ivec2 size = textureSize(u_image, 0);
  ivec2 pixel = clamp(ivec2(floor(uv * vec2(size))), ivec2(0), size - 1);
  uvec4 b = uvec4(round(texelFetch(u_image, pixel, 0) * 255.));
  uint bits = b.r | (b.g << 8) | (b.b << 16) | (b.a << 24);
  if (bits == 0xffffffffu) discard;
  float value = uintBitsToFloat(bits);
  ${SCALAR_STYLE_GLSL}
}`,
      `#version 300 es
uniform vec4 u_rect;
out vec2 uv;
void main(){
  uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  gl_Position = vec4(mix(u_rect.xy,u_rect.zw,uv),0.,1.);
}`,
    ));
    gl.useProgram(p.p);
    gl.bindVertexArray(null);
    gl.uniform1i(p.u_scalar, +image.scalar);
    // WebGL validates both samplers even for RGB. A raw preview may have
    // left an integer page table on unit 1.
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.overviewLut(image.style));
    gl.uniform1i(p.u_lut, 1);
    if (image.scalar) {
      const style = image.style ?? this;
      gl.uniform2f(p.u_ramp, ...style.ramp);
      gl.uniform1i(p.u_discrete, +style.discrete);
      gl.uniform3f(p.u_bg, BG[0], BG[1], BG[2]);
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, image.tex);
    gl.uniform1i(p.u_image, 0);
    gl.uniform4f(
      p.u_rect,
      (2 * (x0 + copy - l)) / (r - l) - 1,
      (2 * (y0 - b)) / (t - b) - 1,
      (2 * (x1 + copy - l)) / (r - l) - 1,
      (2 * (y1 - b)) / (t - b) - 1,
    );
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    this.frame.draws++;
    this.frame.instances++;
    this.frame.scenesDrawn++;
  }
}
