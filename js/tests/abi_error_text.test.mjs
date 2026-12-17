import assert from "node:assert/strict";
import test from "node:test";
import { Abi, AbiError, commandErrorText } from "../host/abi.js";

/** Fake exports whose `rg_command` replays a scripted (code, message) without touching stale bytes. */
function fakeExports(script) {
  const memory = new WebAssembly.Memory({ initial: 4 });
  let next = 8;
  return {
    memory,
    rg_alloc(n) { const p = next; next += n; return p; },
    rg_free() {},
    rg_command(_h, _ip, _il, outPtr, outCap) {
      const { code, message } = script();
      if (message !== undefined) {
        const bytes = new TextEncoder().encode(message);
        const out = new Uint8Array(memory.buffer, outPtr, outCap);
        out.set(bytes);
        out[bytes.length] = 0;
      }
      return code;
    },
  };
}

test("rg_command errors never decode stale reply bytes", () => {
  let step = { code: 0 };
  const x = fakeExports(() => step);
  const abi = new Abi(x);
  // A previous reply left a signed URL in the reused output buffer.
  const stale = new TextEncoder().encode("https://test.invalid/a.tif?sig=SECRET\x01\x02\x03");
  new Uint8Array(x.memory.buffer, abi.outPtr, stale.length).set(stale);
  for (const code of [-3, -4, -1, -2, -7]) {
    step = { code };
    assert.throws(() => abi.run({ out: () => new Uint8Array(4) }), (e) =>
      e instanceof AbiError && e.code === code && !/SECRET|test\.invalid/.test(e.message));
  }
  step = { code: -2, message: "bad command" };
  assert.throws(() => abi.run({ out: () => new Uint8Array(4) }), { message: "bad command" });
});

test("commandErrorText stops at the NUL terminator and ignores message-less codes", () => {
  const buf = new TextEncoder().encode("short\0?sig=SECRET");
  assert.equal(commandErrorText(buf, -1), "short");
  assert.equal(commandErrorText(buf, -3), "ABI output buffer too small");
  assert.equal(commandErrorText(new TextEncoder().encode("no terminator sig=SECRET"), -2), "");
});
