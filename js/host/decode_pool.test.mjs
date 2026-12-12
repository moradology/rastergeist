import test from "node:test";
import assert from "node:assert/strict";
import { CreditPool } from "./scheduler.js";
import { DecodePool, decodeWorkerCap } from "./decode_pool.js";
const turn = () => new Promise(setImmediate);

test("one transferred slab wakes all waiters, but only one can take the credit", async () => {
  const credits = new CreditPool([new ArrayBuffer(32)]);
  const slab = credits.take();
  assert.equal(credits.take(), undefined);
  const transferred = structuredClone(slab, { transfer: [slab] });
  assert.equal(slab.byteLength, 0);
  const waiting = [credits.wait(), credits.wait()];
  let wakes = 0;
  for (const w of waiting) w.then(() => wakes++);
  await turn();
  assert.equal(wakes, 0);
  assert.ok(credits.conserved(1));
  credits.put(transferred);
  await Promise.all(waiting);
  assert.equal(wakes, 2);
  assert.equal(credits.size, 1);
  assert.throws(() => credits.put(transferred));
  assert.equal(credits.take(), transferred);
  assert.equal(credits.take(), undefined);
});

test("worker cap reserves cores and limits memory-constrained and mobile devices", () => {
  for (const [profile, cap] of [
    [{}, 0],
    [{ hardwareConcurrency: 2 }, 0],
    [{ hardwareConcurrency: 3 }, 1],
    [{ hardwareConcurrency: 16, deviceMemory: 2 }, 0],
    [{ hardwareConcurrency: 16, mobile: true }, 2],
    [{ hardwareConcurrency: 8, coarse: true }, 2],
    [{ hardwareConcurrency: 8, coarse: true, deviceMemory: 8 }, 4],
  ]) {
    assert.equal(decodeWorkerCap(profile), cap);
  }
});

test("lazy activation, stale FIFO returns, hard reset and crash recovery", async (t) => {
  let time = 100,
    activations = 0,
    losses = 0,
    unblock;
  const sent = [],
    consumed = [];
  const port = {
    postMessage(m) {
      sent.push(m);
    },
  };
  const pool = new DecodePool({
    cap: 1,
    epoch: 1,
    now: () => time,
    spawn: () => port,
    activate: () => ++activations,
    lost: () => losses++,
    consume: async (m, _, fresh) => {
      if (m.type === "strip")
        await new Promise((r) => {
          unblock = r;
        });
      consumed.push([m.type, fresh()]);
    },
  });
  t.after(() => pool.shrink());
  pool.charge(174, () => true);
  pool.charge(1, () => false);
  assert.equal(pool.lanes.size, 0);
  pool.charge(1, () => true);
  await turn();
  port.onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();
  assert.equal(activations, 1);
  const rec = { worker: 0, fetchId: 4n, epoch: 1, tables: [], blob: new Uint8Array(41) };
  pool.dispatch(rec, { url: "https://example.test" });
  const strip = () => ({ type: "strip", worker: 0, epoch: 1, fetchId: 4n, slab: new ArrayBuffer(8) });
  port.onmessage({ data: strip() });
  port.onmessage({ data: strip() });
  await turn();
  pool.reset(2);
  assert.deepEqual(
    sent.slice(-2).map((m) => m.type),
    ["cancel", "reset"]
  );
  unblock();
  await turn();
  assert.deepEqual(consumed, [["strip", false]]);
  assert.equal(sent.filter((m) => m.type === "credit").length, 2);
  assert.equal(pool.lanes.get(0).held, 0);
  port.onmessage({ data: { type: "cancelled", epoch: 1, worker: 0, fetchId: 4n } });
  await turn();
  assert.equal(pool.routes.size, 0);
  port.onmessageerror();
  assert.equal(losses, 1);
  assert.equal(pool.lanes.size, 0);
  time += 501;
  pool.charge(175, () => true);
  await turn();
  port.onmessage({ data: { type: "ready", epoch: 2 } });
  await turn();
  assert.equal(activations, 2);
});

test("factory handoff connects real ports and a worker release terminates the child", async (t) => {
  const { DecodeWorkerBridge } = await import("./decode_pool.js");
  let childPort,
    plannerPort,
    stopped = 0;
  const bridge = new DecodeWorkerBridge({
    decodeWorkers: 3,
    decodeWorkerUrl: "file:///decoder.js",
    decodeWorkerFactory: (url) => {
      assert.equal(url, "file:///decoder.js");
      return {
        postMessage(m, ports) {
          childPort = structuredClone(m, { transfer: ports }).port;
        },
        terminate() {
          stopped++;
        },
      };
    },
  });
  const planner = {
    postMessage(m, ports) {
      plannerPort = structuredClone(m, { transfer: ports }).ports[0];
    },
  };
  assert.ok(bridge.options.mainDecodeWorkers);
  bridge.handle({ type: "requestDecodePort", token: 1, url: bridge.options.decodeWorkerUrl }, planner);
  t.after(() => {
    childPort.close();
    plannerPort.close();
    bridge.close();
  });
  const reply = new Promise((resolve) => {
    childPort.onmessage = (e) => resolve(e.data);
  });
  plannerPort.postMessage("hello");
  assert.equal(await reply, "hello");
  bridge.handle({ type: "releaseDecodePort", token: 1 }, planner);
  assert.equal(stopped, 1);
});

test("idle shrink waits for quiescence, sends reset and bye, then releases the lane", async (t) => {
  let busy = true,
    lost = 0;
  const messages = [];
  const port = { postMessage: (m) => messages.push(m.type) };
  const pool = new DecodePool({
    cap: 1,
    epoch: 1,
    idleMs: 5,
    busy: () => busy,
    spawn: () => port,
    activate: () => true,
    lost: () => lost++,
  });
  t.after(() => pool.shrink());
  await pool.start();
  port.onmessage({ data: { type: "ready" } });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(lost, 0);
  busy = false;
  await new Promise((r) => setTimeout(r, 20));
  assert.deepEqual(messages.slice(-2), ["reset", "bye"]);
  assert.equal(lost, 1);
});

test("jumbo strips bypass credit return and preserve slab conservation", async (t) => {
  const sent = [],
    consumed = [];
  const port = { postMessage: (m) => sent.push(m) };
  const pool = new DecodePool({
    cap: 1,
    epoch: 1,
    slabs: 1,
    slabBytes: 32,
    spawn: () => port,
    activate: () => true,
    lost: () => {},
    consume: async (m) => consumed.push({ type: m.type, jumbo: Boolean(m.jumbo), byteLen: m.byteLen }),
  });
  t.after(() => pool.shrink());
  await pool.start();
  port.onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();
  const rec = { worker: 0, fetchId: 9n, epoch: 1, tables: [], blob: new Uint8Array(41) };
  pool.dispatch(rec, { url: "https://example.test" });
  port.onmessage({
    data: {
      type: "strip",
      worker: 0,
      epoch: 1,
      fetchId: 9n,
      rowStart: 0,
      rows: 1,
      byteLen: 48,
      slab: new ArrayBuffer(48),
      jumbo: true,
    },
  });
  port.onmessage({
    data: {
      type: "strip",
      worker: 0,
      epoch: 1,
      fetchId: 9n,
      rowStart: 1,
      rows: 1,
      byteLen: 32,
      slab: new ArrayBuffer(32),
    },
  });
  await turn();
  await pool.lanes.get(0).queue;
  assert.deepEqual(consumed, [
    { type: "strip", jumbo: true, byteLen: 48 },
    { type: "strip", jumbo: false, byteLen: 32 },
  ]);
  const credits = sent.filter((m) => m.type === "credit");
  assert.equal(credits.length, 1);
  assert.equal(credits[0].slabs[0].byteLength, 32);
  assert.equal(pool.lanes.get(0).held, 0);
});

test("priming respects capacity, sequential admission, rejection, timeout and re-entrancy", async () => {
  for (const mode of ["ready", "reject", "silent", "disabled"]) {
    const admitted = [];
    let spawned = 0;
    const pool = new DecodePool({
      cap: mode === "disabled" ? 0 : 2,
      activate(i) {
        admitted.push(i);
        return mode !== "reject";
      },
      lost() {},
      spawn() {
        assert.equal(admitted.length, spawned++);
        return {
          postMessage(msg) {
            if (msg.type === "hello" && mode !== "silent") this.onmessage({ data: { type: "ready" } });
          },
        };
      },
    });
    await Promise.all([pool.prime(3, 10), pool.prime(3, 10)]);
    assert.equal(spawned, { ready: 2, reject: 1, silent: 1, disabled: 0 }[mode]);
    assert.deepEqual(admitted, mode === "ready" ? [0, 1] : mode === "reject" ? [0] : []);
    pool.shrink();
  }
});

test("prime grows a 1-lane pool to 2, serializes against charge, and fences late ready after reset", async (t) => {
  const ports = [],
    admitted = [];
  const pool = new DecodePool({
    cap: 4,
    epoch: 1,
    spawn() {
      const port = { postMessage() {} };
      ports.push(port);
      return port;
    },
    activate(w) {
      admitted.push(w);
      return true;
    },
    lost() {},
  });
  t.after(() => pool.shrink());

  // Start lane 0 lazily, then verify prime(2) brings the pool up to 2 lanes
  // while charge() cannot race to spawn a 3rd lane during priming.
  await pool.start();
  assert.equal(ports.length, 1);
  ports[0].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();
  assert.deepEqual(admitted, [0]);

  const p = pool.prime(2, 5000);
  await turn();
  assert.equal(ports.length, 2);
  // Heavy CPU charge while lane 1 is still booting must NOT spawn lane 2.
  pool.charge(200, () => true);
  await turn();
  assert.equal(ports.length, 2);
  ports[1].onmessage({ data: { type: "ready", epoch: 1 } });
  await p;
  assert.deepEqual(admitted, [0, 1]);
  assert.equal(ports.length, 2);

  // Reset fencing: if reset() fires while prime() is waiting on lane 0, a late
  // ready message must NOT call activate() or spawn lane 1.
  pool.shrink();
  ports.length = 0;
  admitted.length = 0;
  const p2 = pool.prime(2, 5000);
  await turn();
  assert.equal(ports.length, 1);
  const stalePort = ports[0];
  pool.reset(2);
  stalePort.onmessage({ data: { type: "ready", epoch: 1 } });
  await p2;
  assert.deepEqual(admitted, [], "stale ready after reset must not call activate()");
  assert.equal(ports.length, 1, "late ready after reset must not spawn another worker");
  assert.equal(pool.lanes.size, 0, "unready lane must be dropped on reset");

  // Timeout drops the silent unready lane so subsequent prime/charge retries succeed.
  let silent = true;
  let closed = 0;
  const retryAdmitted = [];
  const retryPool = new DecodePool({
    cap: 2,
    epoch: 1,
    spawn() {
      return {
        close() { closed++; },
        postMessage(msg) {
          if (msg.type === "hello" && !silent) this.onmessage({ data: { type: "ready", epoch: 1 } });
        },
      };
    },
    activate(w) {
      retryAdmitted.push(w);
      return true;
    },
    lost() {},
  });
  t.after(() => retryPool.shrink());
  await retryPool.prime(2, 10);
  assert.equal(retryPool.lanes.size, 0, "timed-out unready lane must be dropped");
  assert.equal(closed, 1, "timed-out worker port must be closed");
  silent = false;
  await retryPool.prime(2, 5000);
  assert.deepEqual(retryAdmitted, [0, 1], "subsequent prime retry must succeed after timeout");
});
