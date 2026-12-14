// Both planner and decoder use exactly the same pixel layout and lifetimes.
export class FallbackError extends Error {}
let frames = 0,
  decoders = 0;
export function openJpegResources() {
  return { frames, decoders };
}

function abortError(signal) {
  if (signal?.reason instanceof Error) return signal.reason;
  const err = new Error(typeof signal?.reason === "string" ? signal.reason : "native JPEG decode aborted");
  err.name = "AbortError";
  return err;
}

export function isAbortError(_error, signal) {
  return Boolean(signal?.aborted);
}

function raceAbort(promise, signal, onAbort) {
  if (!signal) return promise;
  if (signal.aborted) {
    try { onAbort?.(); } catch {}
    promise?.catch?.(() => {});
    return Promise.reject(abortError(signal));
  }
  let onSignal;
  const aborted = new Promise((_, reject) => {
    onSignal = () => {
      try { onAbort?.(); } catch {}
      reject(abortError(signal));
    };
    signal.addEventListener("abort", onSignal, { once: true });
  });
  promise?.catch?.(() => {});
  return Promise.race([promise, aborted]).finally(() => {
    signal.removeEventListener("abort", onSignal);
  });
}

export class JpegFallback {
  constructor() {
    this.failed = new Set();
  }
  clear() {
    this.failed.clear();
  }
  async decode(key, bytes, spec, opts) {
    if (opts?.signal?.aborted) throw abortError(opts.signal);
    const id = key[0] + "/" + key[1];
    if (this.failed.has(id)) throw new FallbackError("native JPEG disabled for this IFD");
    try {
      return await decodeJpegNative(bytes, spec, opts);
    } catch (error) {
      if (!isAbortError(error, opts?.signal)) this.failed.add(id);
      throw error;
    }
  }
}

function unpack(bytes, bgra, bands) {
  const pixels = new Uint8Array((bytes.length / 4) * bands);
  for (let i = 0, j = 0; i < bytes.length; i += 4) {
    pixels[j++] = bytes[i + (bgra ? 2 : 0)];
    if (bands === 3) {
      pixels[j++] = bytes[i + 1];
      pixels[j++] = bytes[i + (bgra ? 0 : 2)];
    }
  }
  return pixels;
}

async function copyFrame(frame, { width, height, spp, photometric }, wasm) {
  const format = frame.format;
  const { codedWidth, codedHeight } = frame;
  if (codedWidth < width || codedHeight < height)
    throw new Error("JPEG frame dimensions smaller than TIFF");
  const rect = { x: 0, y: 0, width, height };
  if (["RGBA", "RGBX", "BGRA", "BGRX"].includes(format)) {
    const bytes = new Uint8Array(width * height * 4);
    await frame.copyTo(bytes, { rect, layout: [{ offset: 0, stride: width * 4 }] });
    return unpack(bytes, format[0] === "B", spp);
  }
  const yuv = typeof format === "string" && (format.startsWith("I4") || format.startsWith("NV"));
  if (yuv && photometric === 2) throw new FallbackError("RGB TIFF yielded YUV frame");
  const planar = ["I420", "I422", "I444"].includes(format);
  if (!planar || frame.colorSpace?.fullRange === false)
    throw new Error("unsupported native JPEG frame format");
  const codedCw = format === "I444" ? codedWidth : Math.ceil(codedWidth / 2);
  const codedCh = format === "I420" ? Math.ceil(codedHeight / 2) : codedHeight;
  const codedN = codedWidth * codedHeight;
  const codedC = codedCw * codedCh;
  const reqLayout = [
    { offset: 0, stride: codedWidth },
    { offset: codedN, stride: codedCw },
    { offset: codedN + codedC, stride: codedCw },
  ];
  const rawSize =
    typeof frame.allocationSize === "function"
      ? Math.max(codedN + 2 * codedC, frame.allocationSize())
      : codedN + 2 * codedC;
  const raw = new Uint8Array(rawSize);
  const actualLayout = (await frame.copyTo(raw, { layout: reqLayout })) ?? reqLayout;
  const n = width * height;
  const cw = format === "I444" ? width : Math.ceil(width / 2);
  const ch = format === "I420" ? Math.ceil(height / 2) : height;
  const c = cw * ch;
  const planes = new Uint8Array(n + 2 * c);
  const copyPlane = (idx, dstOff, pw, ph) => {
    const { offset, stride } = actualLayout[idx];
    for (let y = 0; y < ph; y++)
      planes.set(raw.subarray(offset + y * stride, offset + y * stride + pw), dstOff + y * pw);
  };
  copyPlane(0, 0, width, height);
  if (spp === 1) return planes.subarray(0, n);
  copyPlane(1, n, cw, ch);
  copyPlane(2, n + c, cw, ch);
  const size = planes.length + 3 * n;
  const ptr = wasm.rg_alloc(size);
  if (!ptr) throw new Error("JPEG plane allocation failed");
  try {
    new Uint8Array(wasm.memory.buffer, ptr, planes.length).set(planes);
    const dst = ptr + planes.length;
    if (wasm.rg_dec_ycbcr_to_rgb(ptr, Number(format.slice(1)), width, height, dst) < 0)
      throw new Error("JPEG plane conversion failed");
    return new Uint8Array(wasm.memory.buffer, dst, n * 3).slice();
  } finally {
    wasm.rg_free(ptr, size);
  }
}

const bitmapOptions = {
  colorSpaceConversion: "none", premultiplyAlpha: "none", imageOrientation: "from-image",
};

// The byte fallback draws into an sRGB canvas. Keep pictures with possible
// orientation, ICC, or vendor colour metadata on their existing decode path.
// JPEG entropy escapes FF as FF00, so this also sees markers after a scan.
function plainJpeg(bytes) {
  for (let i = bytes.indexOf(255); i >= 0; i = bytes.indexOf(255, i + 1)) {
    const marker = bytes[i + 1];
    if (marker >= 0xe1 && marker <= 0xef && marker !== 0xee) return false;
  }
  return true;
}

function identityRgbFrame(frame, {width, height}) {
  const cs = frame.colorSpace, rect = frame.visibleRect;
  return ["RGBA", "RGBX", "BGRA", "BGRX"].includes(frame.format) &&
    frame.codedWidth >= width && frame.codedHeight >= height &&
    frame.displayWidth === frame.codedWidth && frame.displayHeight === frame.codedHeight &&
    rect?.x === 0 && rect.y === 0 && rect.width === frame.codedWidth && rect.height === frame.codedHeight &&
    frame.rotation === 0 && frame.flip === false &&
    cs?.matrix === "rgb" && cs.fullRange === true && cs.primaries === "bt709" &&
    cs.transfer === "iec61966-2-1";
}

// Return null only after the host synchronously accepted the same image that
// the byte path would have copied. Failing to upload leaves that image open
// for copyFrame or canvas readback without a second JPEG decode.
export async function decodeJpegNative(spliced, spec, { env = globalThis, wasm, uploadBitmap, signal } = {}) {
  if (signal?.aborted) throw abortError(signal);
  const { width, height, spp } = spec;
  if (spec.nativeEligible === false || !(width > 0 && height > 0 && (spp === 1 || spp === 3)))
    throw new FallbackError("unsupported JPEG block layout");
  const direct = typeof uploadBitmap === "function" && spec.nativeEligible && spp === 3 &&
    typeof env.createImageBitmap === "function" && plainJpeg(spliced);
  let reason;
  if (typeof env.ImageDecoder === "function") {
    let decoder, image, decoderClosed = false;
    const closeDecoder = () => {
      if (decoder && !decoderClosed) {
        decoderClosed = true;
        decoders--;
        decoder.close();
      }
    };
    try {
      if (
        env.ImageDecoder.isTypeSupported &&
        !(await raceAbort(env.ImageDecoder.isTypeSupported("image/jpeg"), signal))
      )
        throw new Error("JPEG unsupported by ImageDecoder");
      if (signal?.aborted) throw abortError(signal);
      decoder = new env.ImageDecoder({ data: spliced, type: "image/jpeg", colorSpaceConversion: "none" });
      decoders++;
      let decodeAborted = false;
      const decodePromise = decoder.decode({ frameIndex: 0, completeFramesOnly: true });
      decodePromise.then((res) => {
        if (decodeAborted) res?.image?.close?.();
      }, () => {});
      ({ image } = await raceAbort(decodePromise, signal, () => {
        decodeAborted = true;
        closeDecoder();
      }));
      frames++;
      if (direct && identityRgbFrame(image, spec)) {
        let bitmap, bitmapAborted = false;
        try {
          const bitmapPromise = env.createImageBitmap(image, bitmapOptions);
          bitmapPromise.then((bm) => {
            if (bitmapAborted) bm?.close?.();
          }, () => {});
          bitmap = await raceAbort(bitmapPromise, signal, () => {
            bitmapAborted = true;
          });
          if (bitmap.width >= width && bitmap.height >= height && uploadBitmap(bitmap)) return null;
        } catch (e) {
          if (isAbortError(e, signal)) throw e;
          // Drivers can reject VideoFrame sources even when Blob sources work.
        } finally {
          bitmap?.close();
        }
      }
      return await raceAbort(copyFrame(image, spec, wasm), signal);
    } catch (e) {
      if (isAbortError(e, signal)) throw e;
      if (e instanceof FallbackError) throw e;
      reason = e;
    } finally {
      try {
        if (image) {
          image.close();
          frames--;
        }
      } finally {
        closeDecoder();
      }
    }
  }
  if (signal?.aborted) throw abortError(signal);
  if (typeof env.createImageBitmap === "function" && typeof env.OffscreenCanvas === "function") {
    let bitmap, bitmapAborted = false;
    try {
      const bitmapPromise = env.createImageBitmap(new Blob([spliced], { type: "image/jpeg" }), bitmapOptions);
      bitmapPromise.then((bm) => {
        if (bitmapAborted) bm?.close?.();
      }, () => {});
      bitmap = await raceAbort(bitmapPromise, signal, () => {
        bitmapAborted = true;
      });
      if (bitmap.width < width || bitmap.height < height)
        throw new Error("JPEG bitmap dimensions smaller than TIFF");
      if (direct) {
        try {
          if (uploadBitmap(bitmap)) return null;
        } catch {
          // Transient upload rejections (e.g. target changed during upload) fall back to byte copy
          // instead of permanently blacklisting the IFD in JpegFallback.failed.
        }
      }
      const ctx = new env.OffscreenCanvas(width, height).getContext("2d", { willReadFrequently: true });
      ctx.drawImage(bitmap, 0, 0, width, height, 0, 0, width, height);
      return unpack(ctx.getImageData(0, 0, width, height).data, false, spp);
    } catch (e) {
      if (isAbortError(e, signal)) throw e;
      reason = e;
    } finally {
      bitmap?.close();
    }
  }
  throw new FallbackError(reason?.message ?? "no native JPEG decoder");
}
