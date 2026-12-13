// Screen Patches compositor: front = last completed frame, back = streaming frame.
//
// `state` is exactly one of these, naming the Web Mercator bounds each layer covers:
//   { name: "empty" }
//   { name: "streaming", back }        nothing completed yet to show underneath
//   { name: "presented", front }
//   { name: "swapping", front, back }  the last frame shows until the new one's patches arrive
// A query without map bounds streams in "empty": its back texture is drawn untransformed.
//
// The textures (back RGBA8, arrival mask R8, front RGBA8) are allocated and
// released together. The state is tracked without them too (2D canvas fallback).

const EMPTY = Object.freeze({ name: "empty" });

function stateOf(front, back) {
  if (front) return back ? { name: "swapping", front, back } : { name: "presented", front };
  return back ? { name: "streaming", back } : EMPTY;
}

export class Patches {
  #ledger;
  #createTexture;
  #gl = null;
  #textures = null; // { front, back, mask }
  #maskFill = null; // reusable 0xFF buffer for marking arrived patches in the mask
  width = 0;
  height = 0;
  hasBackPixels = false;
  state = EMPTY;

  constructor(ledger, createTexture) {
    this.#ledger = ledger;
    this.#createTexture = createTexture;
  }

  get front() {
    return this.state.front ?? null;
  }

  get back() {
    return this.state.back ?? null;
  }

  /** GPU bytes held: two RGBA8 textures and the R8 mask. */
  get bytes() {
    return this.width * this.height * 9;
  }

  /** Release textures of another size, before the drawing buffer is resized. */
  fit(width, height) {
    if (this.width !== width || this.height !== height) this.release();
  }

  /**
   * Provide cleared back and mask textures of `width` x `height`. The front
   * layer survives only if asked for and the size is unchanged.
   */
  allocate(gl, width, height, preserveFront) {
    this.fit(width, height);
    if (this.#textures) {
      if (!this.#clear(this.#textures.back) || !this.#clear(this.#textures.mask)) {
        this.release();
        throw new Error(`WebGL2 texture clear failed for ${width}x${height}`);
      }
      this.hasBackPixels = false;
      if (!preserveFront) this.state = stateOf(null, this.back);
      return;
    }
    this.#gl = gl;
    this.width = width;
    this.height = height;
    const textures = this.#textures = {};
    try {
      for (const [name, format, bpp] of [["front", gl.RGBA8, 4], ["back", gl.RGBA8, 4], ["mask", gl.R8, 1]]) {
        textures[name] = this.#createTexture(gl, format, width, height);
        this.#ledger.account(width * height * bpp);
      }
      this.state = stateOf(null, this.back);
      if (![textures.front, textures.back, textures.mask].every((t) => this.#clear(t))) {
        throw new Error(`WebGL2 texture allocation failed for ${width}x${height}`);
      }
    } catch (error) {
      this.release();
      throw error;
    }
  }

  release() {
    for (const [name, bpp] of [["front", 4], ["back", 4], ["mask", 1]]) {
      const texture = this.#textures?.[name];
      if (texture) {
        this.#gl.deleteTexture(texture);
        this.#ledger.account(-this.width * this.height * bpp);
      }
    }
    this.#textures = this.#gl = this.#maskFill = null;
    this.width = this.height = 0;
    this.hasBackPixels = false;
    this.state = EMPTY;
  }

  /** Forget the completed frame, including its pixels (cold reload). */
  dropFront() {
    this.state = stateOf(null, this.back);
    if (this.#textures && !this.#clear(this.#textures.front)) {
      this.release();
      return false;
    }
    return true;
  }

  /** Start streaming a frame covering `bounds` (null: no map transform). */
  stream(bounds) {
    this.state = stateOf(this.front, bounds);
  }

  /** Promote a completed (or interrupted partial) back layer to front. Needs textures and back bounds. */
  swap() {
    const t = this.#textures;
    if (t) {
      if (!this.#clear(t.mask)) {
        this.release();
        return false;
      }
      [t.front, t.back] = [t.back, t.front];
    }
    this.hasBackPixels = false;
    this.state = stateOf(this.back, null);
    return true;
  }

  /** Bind back, mask and front to texture units 0, 1 and 2. */
  bind() {
    const gl = this.#gl;
    if (!gl) return;
    const { back, mask, front } = this.#textures;
    for (const [unit, texture] of [[gl.TEXTURE0, back], [gl.TEXTURE1, mask], [gl.TEXTURE2, front]]) {
      gl.activeTexture(unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
    }
  }

  /** Write one RGBA patch into the back layer and mark it arrived. */
  upload(x, y, w, h, pixels) {
    const gl = this.#gl;
    if (!gl) return;
    this.hasBackPixels = true;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.#textures.back);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    // Mark the arrived patch so arriving alpha=0 nodata overrides a stale front.
    const length = w * h;
    if (!this.#maskFill || this.#maskFill.byteLength < length) {
      this.#maskFill = new Uint8Array(Math.max(length, 64 * 64)).fill(255);
    }
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.#textures.mask);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, w, h, gl.RED, gl.UNSIGNED_BYTE, this.#maskFill.subarray(0, length));
  }

  #clear(texture) {
    const gl = this.#gl;
    const fb = gl.createFramebuffer();
    if (!fb) return false;
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      if (ok) {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
      return ok;
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteFramebuffer(fb);
    }
  }
}
