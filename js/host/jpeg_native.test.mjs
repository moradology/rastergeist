import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { decodeJpegNative, JpegFallback, FallbackError, openJpegResources } from "./jpeg_native.js";
const { instance } = await WebAssembly.instantiate(
  await readFile(new URL("../../dist/wasm/rg_wasm.wasm", import.meta.url))
);
const wasm = instance.exports,
  jpeg = new Uint8Array([255, 216]);
const idle = () => assert.deepEqual(openJpegResources(), { frames: 0, decoders: 0 });
for (const format of ["RGBA", "BGRA", "RGBX", "BGRX", "I420", "I422", "I444"]) {
  test(
    format + " native copy uses explicit planes, preserves channel order and closes both resources",
    async () => {
      let closed = 0;
      class ImageDecoder {
        constructor(o) {
          assert.equal(o.colorSpaceConversion, "none");
        }
        async decode() {
          return {
            image: {
              format,
              codedWidth: 3,
              codedHeight: 3,
              close() {
                closed++;
              },
              async copyTo(dst, { layout }) {
                if (format[0] === "I") {
                  dst.fill(128, 0, 9);
                  dst.fill(180, layout[1].offset, layout[2].offset);
                  dst.fill(128, layout[2].offset);
                } else
                  for (let i = 0; i < dst.length; i += 4)
                    dst.set(format[0] === "B" ? [220, 110, 128, 255] : [128, 110, 220, 255], i);
              },
            },
          };
        }
        close() {
          closed++;
        }
      }
      for (const spp of [1, 3]) {
        const p = await decodeJpegNative(jpeg, { width: 3, height: 3, spp }, { env: { ImageDecoder }, wasm });
        assert.deepEqual(
          [...p],
          Array.from({ length: 9 }, () => (spp === 1 ? [128] : [128, 110, 220])).flat()
        );
        idle();
      }
      assert.equal(closed, 4);
    }
  );
}
test("bitmap fallback checks dimensions, reads RGB without premultiplication, and closes", async () => {
  let closed = 0;
  const env = {
    ImageDecoder: class {
      async decode() {
        throw Error("unsupported");
      }
      close() {
        closed++;
      }
    },
    async createImageBitmap(_, opts) {
      assert.deepEqual(opts, {
        colorSpaceConversion: "none",
        premultiplyAlpha: "none",
        imageOrientation: "from-image",
      });
      return {
        width: 1,
        height: 1,
        close() {
          closed++;
        },
      };
    },
    OffscreenCanvas: class {
      getContext(_, opts) {
        assert.ok(opts.willReadFrequently);
        return {
          drawImage() {},
          getImageData() {
            return { data: [3, 7, 11, 255] };
          },
        };
      }
    },
  };
  assert.deepEqual([...(await decodeJpegNative(jpeg, { width: 1, height: 1, spp: 3 }, { env }))], [3, 7, 11]);
  assert.equal(closed, 2);
  idle();
});
test("runtime failure is sticky per source and IFD, including copy failures", async () => {
  const sticky = new JpegFallback();
  let opens = 0,
    closes = 0;
  const env = {
    ImageDecoder: class {
      constructor() {
        opens++;
      }
      async decode() {
        return {
          image: {
            codedWidth: 1,
            codedHeight: 1,
            format: "RGBA",
            copyTo() {
              throw Error("bad frame");
            },
            close() {
              closes++;
            },
          },
        };
      }
      close() {
        closes++;
      }
    },
  };
  for (const key of [
    [1, 2, 0],
    [1, 2, 1],
    [1, 3, 0],
    [2, 2, 0],
  ]) {
    await assert.rejects(sticky.decode(key, jpeg, { width: 1, height: 1, spp: 3 }, { env }), FallbackError);
    idle();
  }
  assert.equal(opens, 3);
  assert.equal(closes, 6);
});

test("MCU-padded 16x16 coded frame crops cleanly to 15x16 without sticky fallback", async () => {
  const sticky = new JpegFallback();
  // Planar I420 with padded PlaneLayout stride (20 bytes/row for Y, 12 bytes/row for U/V)
  const planarEnv = {
    ImageDecoder: class {
      async decode() {
        return {
          image: {
            format: "I420",
            codedWidth: 16,
            codedHeight: 16,
            allocationSize: () => 20 * 16 + 12 * 8 * 2,
            async copyTo(dst) {
              const yLayout = { offset: 0, stride: 20 };
              const uLayout = { offset: 20 * 16, stride: 12 };
              const vLayout = { offset: 20 * 16 + 12 * 8, stride: 12 };
              for (let y = 0; y < 16; y++) {
                for (let x = 0; x < 16; x++) dst[yLayout.offset + y * 20 + x] = x < 15 ? 128 : 0;
              }
              dst.fill(128, uLayout.offset, uLayout.offset + 12 * 8);
              dst.fill(128, vLayout.offset, vLayout.offset + 12 * 8);
              return [yLayout, uLayout, vLayout];
            },
            close() {},
          },
        };
      }
      close() {}
    },
  };
  const outI420 = await sticky.decode(
    [10, 0, 0],
    jpeg,
    { width: 15, height: 16, spp: 3, photometric: 6 },
    { env: planarEnv, wasm }
  );
  assert.equal(outI420.length, 15 * 16 * 3);
  assert.ok(outI420.every((v) => v === 128));
  assert.equal(sticky.failed.size, 0);
  idle();

  // Packed RGBA crops via rect {0, 0, 15, 16}
  const rgbaEnv = {
    ImageDecoder: class {
      async decode() {
        return {
          image: {
            format: "RGBA",
            codedWidth: 16,
            codedHeight: 16,
            async copyTo(dst, opts) {
              assert.deepEqual(opts.rect, { x: 0, y: 0, width: 15, height: 16 });
              for (let i = 0; i < dst.length; i += 4) dst.set([40, 80, 120, 255], i);
            },
            close() {},
          },
        };
      }
      close() {}
    },
  };
  const outRgba = await sticky.decode(
    [10, 0, 1],
    jpeg,
    { width: 15, height: 16, spp: 3, photometric: 2 },
    { env: rgbaEnv, wasm }
  );
  assert.equal(outRgba.length, 15 * 16 * 3);
  assert.deepEqual([...outRgba.subarray(0, 3)], [40, 80, 120]);
  assert.equal(sticky.failed.size, 0);
  idle();

  // createImageBitmap crops with 9-arg drawImage
  let drawArgs;
  const bmpEnv = {
    async createImageBitmap() {
      return { width: 16, height: 16, close() {} };
    },
    OffscreenCanvas: class {
      getContext() {
        return {
          drawImage(...args) {
            drawArgs = args.slice(1);
          },
          getImageData: () => ({ data: new Uint8ClampedArray(15 * 16 * 4).fill(77) }),
        };
      }
    },
  };
  const outBmp = await sticky.decode(
    [10, 0, 2],
    jpeg,
    { width: 15, height: 16, spp: 3, photometric: 6 },
    { env: bmpEnv }
  );
  assert.deepEqual(drawArgs, [0, 0, 15, 16, 0, 0, 15, 16]);
  assert.equal(outBmp.length, 15 * 16 * 3);
  assert.equal(sticky.failed.size, 0);
  idle();

  // Reject codedWidth < width
  const smallEnv = {
    ImageDecoder: class {
      async decode() {
        return {
          image: { format: "RGBA", codedWidth: 14, codedHeight: 16, async copyTo() {}, close() {} },
        };
      }
      close() {}
    },
  };
  await assert.rejects(
    decodeJpegNative(jpeg, { width: 15, height: 16, spp: 3, photometric: 6 }, { env: smallEnv, wasm }),
    FallbackError
  );
  idle();
});

test("photometric=2 with planar YUV throws FallbackError, triggers sticky fallback, and leaks 0 handles", async () => {
  const sticky = new JpegFallback();
  let opens = 0,
    bitmapCalls = 0;
  const env = {
    ImageDecoder: class {
      constructor() {
        opens++;
      }
      async decode() {
        return {
          image: { format: "I420", codedWidth: 16, codedHeight: 16, async copyTo() {}, close() {} },
        };
      }
      close() {}
    },
    async createImageBitmap() {
      bitmapCalls++;
      return { width: 16, height: 16, close() {} };
    },
    OffscreenCanvas: class {},
  };
  await assert.rejects(
    sticky.decode([7, 0, 0], jpeg, { width: 16, height: 16, spp: 3, photometric: 2 }, { env, wasm }),
    FallbackError
  );
  idle();
  assert.equal(opens, 1);
  assert.equal(bitmapCalls, 0);
  // Sticky fallback prevents a second ImageDecoder attempt for the same (source, ifd)
  await assert.rejects(
    sticky.decode([7, 0, 1], jpeg, { width: 16, height: 16, spp: 3, photometric: 2 }, { env, wasm }),
    FallbackError
  );
  assert.equal(opens, 1);
  idle();
});
