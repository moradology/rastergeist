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

test("graceful shrink waits for byeAck before terminate/close, bounds wait by timeout, while lost drops immediately", async (t) => {
  // 1. Graceful shrink waits for byeAck.
  let terminated = 0;
  let closed = 0;
  const sent = [];
  const port = {
    postMessage(m) { sent.push(m.type); },
    terminate() { terminated++; },
    close() { closed++; },
  };
  const pool = new DecodePool({
    cap: 1,
    epoch: 1,
    byeAckMs: 200,
    spawn: () => port,
    activate: () => true,
    lost: () => {},
  });
  await pool.start();
  port.onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();

  pool.shrink();
  assert.deepEqual(sent.slice(-2), ["reset", "bye"]);
  assert.equal(terminated, 0, "graceful shrink must not terminate before byeAck");
  assert.equal(closed, 0, "graceful shrink must not close before byeAck");

  port.onmessage({ data: { type: "byeAck", epoch: 1 } });
  assert.equal(terminated, 1, "terminate must run upon byeAck");
  assert.equal(closed, 1, "close must run upon byeAck");

  // 2. Graceful shrink falls back to terminate/close after byeAckMs if byeAck never arrives.
  let t2 = 0, c2 = 0;
  const silentPort = {
    postMessage() {},
    terminate() { t2++; },
    close() { c2++; },
  };
  const pool2 = new DecodePool({
    cap: 1,
    epoch: 1,
    byeAckMs: 25,
    spawn: () => silentPort,
    activate: () => true,
    lost: () => {},
  });
  await pool2.start();
  silentPort.onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();

  pool2.shrink();
  assert.equal(t2, 0);
  await new Promise((r) => setTimeout(r, 50));
  assert.equal(t2, 1, "fallback timeout must terminate unresponsive worker");
  assert.equal(c2, 1, "fallback timeout must close unresponsive port");

  // 3. Error / lost drop terminates immediately without waiting for byeAck.
  let t3 = 0, c3 = 0;
  const lostPort = {
    postMessage() {},
    terminate() { t3++; },
    close() { c3++; },
  };
  const pool3 = new DecodePool({
    cap: 1,
    epoch: 1,
    byeAckMs: 500,
    spawn: () => lostPort,
    activate: () => true,
    lost: () => {},
  });
  t.after(() => pool3.shrink());
  await pool3.start();
  lostPort.onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();

  lostPort.onmessage({ data: { type: "lost", cause: "boom" } });
  assert.equal(t3, 1, "lost drop must terminate immediately");
  assert.equal(c3, 1, "lost drop must close immediately");
});

test("refused activate applies exponential backoff capped at 30s and resets on success or reset()", async (t) => {
  let time = 1000;
  let allowActivate = false;
  let spawns = 0;
  const pool = new DecodePool({
    cap: 2,
    epoch: 1,
    now: () => time,
    spawn() {
      spawns++;
      return {
        postMessage(msg) {
          if (msg.type === "hello") this.onmessage({ data: { type: "ready", epoch: msg.epoch } });
        },
      };
    },
    activate: () => allowActivate,
    lost: () => {},
  });
  t.after(() => pool.shrink());

  const expectedBackoffs = [1000, 2000, 4000, 8000, 16000, 30000, 30000];
  for (let i = 0; i < expectedBackoffs.length; i++) {
    pool.charge(175, () => true);
    await turn();
    assert.equal(spawns, i + 1, `spawn #${i + 1} should occur`);
    assert.equal(pool.lanes.size, 0, "refused lane must be dropped");
    assert.equal(pool.nextSpawn, time + expectedBackoffs[i], `backoff #${i + 1} should be ${expectedBackoffs[i]}ms`);

    // Charging 1ms before backoff expires must NOT spawn.
    time += expectedBackoffs[i] - 1;
    pool.charge(175, () => true);
    await turn();
    assert.equal(spawns, i + 1, "charge during backoff must not spawn");
    time += 1;
  }

  // reset() clears backoff immediately so charge() can spawn without waiting 30s.
  pool.charge(175, () => true);
  await turn();
  const spawnsBeforeReset = spawns;
  assert.equal(pool.nextSpawn, time + 30000);
  pool.reset(2);
  assert.equal(pool.nextSpawn, 0);
  assert.equal(pool.activateBackoffMs, 0);

  // Successful activation also resets backoff to 0.
  allowActivate = true;
  pool.charge(175, () => true);
  await turn();
  assert.equal(spawns, spawnsBeforeReset + 1);
  assert.equal(pool.lanes.size, 1);
  assert.equal(pool.activateBackoffMs, 0);
});

test("charge-started lane has startup deadline and unblocks adaptive growth after hung spawn or hello", async (t) => {
  let time = 100;
  let attempt = 0;
  let closed = 0;
  let admitted = 0;
  const pool = new DecodePool({
    cap: 1,
    epoch: 1,
    now: () => time,
    startTimeoutMs: 25,
    spawn() {
      attempt++;
      if (attempt === 1) return new Promise(() => {}); // Hung spawn!
      if (attempt === 2) {
        return {
          postMessage() {}, // Hung hello (never sends ready)!
          close() { closed++; },
        };
      }
      return {
        postMessage(msg) {
          if (msg.type === "hello") this.onmessage({ data: { type: "ready", epoch: 1 } });
        },
      };
    },
    activate: () => { admitted++; return true; },
    lost: () => {},
  });
  t.after(() => pool.shrink());

  // Attempt 1: hung spawn drops after startTimeoutMs.
  pool.charge(175, () => true);
  assert.equal(pool.lanes.size, 1);
  await new Promise((r) => setTimeout(r, 45));
  assert.equal(pool.lanes.size, 0, "hung spawn must be dropped after startTimeoutMs");

  // Attempt 2: hung hello drops after startTimeoutMs and closes port.
  time += 600;
  pool.charge(175, () => true);
  await turn();
  assert.equal(pool.lanes.size, 1);
  await new Promise((r) => setTimeout(r, 45));
  assert.equal(pool.lanes.size, 0, "hung hello must be dropped after startTimeoutMs");
  assert.equal(closed, 1, "hung hello port must be closed");

  // Attempt 3: adaptive growth succeeds once hung lanes are cleared.
  time += 600;
  pool.charge(175, () => true);
  await turn();
  assert.equal(admitted, 1);
  assert.equal(pool.lanes.size, 1);
});

test("idle timer skips shrink while a lane is starting or priming, and clears when last lane drops", async (t) => {
  const ports = [];
  let losses = 0;
  const pool = new DecodePool({
    cap: 2,
    epoch: 1,
    idleMs: 20,
    startTimeoutMs: 5000,
    busy: () => false,
    spawn() {
      const p = { postMessage() {}, close() {} };
      ports.push(p);
      return p;
    },
    activate: () => true,
    lost: () => { losses++; },
  });
  t.after(() => pool.shrink());

  // Lane 0 becomes ready and arms the 20ms idle timer.
  await pool.start();
  ports[0].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();
  assert.ok(pool.timer, "idle timer should be armed after lane 0 is ready");

  // Start lane 1 (unready): idle timer fires while lane 1 is still starting and must NOT shrink.
  void pool.start();
  await turn();
  assert.equal(pool.lanes.size, 2);
  await new Promise((r) => setTimeout(r, 35));
  assert.equal(pool.lanes.size, 2, "idle timer must not shrink while another lane is starting");
  assert.equal(losses, 0);

  // Drop both lanes -> lanes.size === 0 must clear the idle timer.
  ports[0].onmessageerror();
  ports[1].onmessageerror();
  assert.equal(pool.lanes.size, 0);
  assert.equal(pool.timer, null, "dropping the last lane must clear the idle timer");
});

test("per-lane try/catch in cancel(), reset(), and shrink() isolates throwing ports", async (t) => {
  // 1. reset() and cancel() isolate a throwing lane so remaining lanes still receive reset/cancel.
  let throwOnLane0 = false;
  const lane1Msgs = [];
  const lostWorkers = [];
  const ports = [];
  const pool = new DecodePool({
    cap: 2,
    epoch: 1,
    spawn(_url, worker) {
      const p = {
        postMessage(m) {
          if (worker === 0 && throwOnLane0) throw new Error("detached port 0");
          if (worker === 1) lane1Msgs.push(m.type);
        },
        close() {},
      };
      ports.push(p);
      return p;
    },
    activate: () => true,
    lost: (w) => lostWorkers.push(w),
  });
  t.after(() => pool.shrink());

  await pool.start();
  ports[0].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();
  await pool.start();
  ports[1].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();

  pool.dispatch({ worker: 0, fetchId: 1n, epoch: 1, tables: [], blob: new Uint8Array(41) }, { url: "https://example.test/a" });
  pool.dispatch({ worker: 1, fetchId: 2n, epoch: 1, tables: [], blob: new Uint8Array(41) }, { url: "https://example.test/b" });

  throwOnLane0 = true;
  assert.doesNotThrow(() => pool.reset(2));
  assert.deepEqual(lostWorkers, [0], "throwing lane 0 must be dropped");
  assert.equal(pool.lanes.has(0), false);
  assert.equal(pool.lanes.has(1), true, "healthy lane 1 must survive lane 0 throw");
  assert.deepEqual(lane1Msgs.slice(-2), ["cancel", "reset"], "lane 1 must still receive cancel and reset");

  // 2. shrink() isolates a throwing lane so remaining lanes still get reset + bye.
  const shrinkMsgs = [];
  const shrinkLost = [];
  const shrinkPorts = [];
  let throwShrink0 = false;
  const pool2 = new DecodePool({
    cap: 2,
    epoch: 1,
    byeAckMs: 0,
    spawn(_url, worker) {
      const p = {
        postMessage(m) {
          if (worker === 0 && throwShrink0) throw new Error("port 0 dead on shrink");
          if (worker === 1) shrinkMsgs.push(m.type);
        },
        terminate() {},
        close() {},
      };
      shrinkPorts.push(p);
      return p;
    },
    activate: () => true,
    lost: (w) => shrinkLost.push(w),
  });
  await pool2.start();
  shrinkPorts[0].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();
  await pool2.start();
  shrinkPorts[1].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();

  throwShrink0 = true;
  assert.doesNotThrow(() => pool2.shrink());
  assert.equal(pool2.lanes.size, 0);
  assert.deepEqual(shrinkLost, [0, 1], "both lanes must report lost on shrink");
  assert.deepEqual(shrinkMsgs.slice(-2), ["reset", "bye"], "lane 1 must still receive reset and bye");
});

test("startup timeout and reset abort spawn AbortSignal passed as 3rd arg to spawn()", async (t) => {
  const signals = [];
  let abortEvents = 0;
  const pool = new DecodePool({
    cap: 2,
    epoch: 1,
    startTimeoutMs: 25,
    spawn(_url, _worker, signal) {
      assert.ok(signal instanceof AbortSignal, "3rd arg to spawn() must be an AbortSignal");
      signals.push(signal);
      signal.addEventListener("abort", () => abortEvents++, { once: true });
      return new Promise(() => {}); // Hung spawn
    },
    activate: () => true,
    lost: () => {},
  });
  t.after(() => pool.shrink());

  // 1. Startup timeout aborts the pending spawn signal.
  void pool.start();
  assert.equal(signals.length, 1);
  assert.equal(signals[0].aborted, false);
  await new Promise((r) => setTimeout(r, 45));
  assert.equal(signals[0].aborted, true, "startup timeout must abort spawn signal");
  assert.equal(abortEvents, 1);
  assert.equal(pool.lanes.size, 0);

  // 2. reset() also aborts an in-flight spawn signal immediately.
  void pool.start();
  assert.equal(signals.length, 2);
  assert.equal(signals[1].aborted, false);
  pool.reset(2);
  assert.equal(signals[1].aborted, true, "reset() must abort pending spawn signal");
  assert.equal(abortEvents, 2);
  assert.equal(pool.lanes.size, 0);
});

test("prime() respects activation backoff and successful activation clears both activateBackoffMs and nextSpawn", async (t) => {
  let time = 1000;
  let allowActivate = false;
  let spawns = 0;
  const pool = new DecodePool({
    cap: 2,
    epoch: 1,
    now: () => time,
    spawn() {
      spawns++;
      return {
        postMessage(msg) {
          if (msg.type === "hello") this.onmessage({ data: { type: "ready", epoch: msg.epoch } });
        },
      };
    },
    activate: () => allowActivate,
    lost: () => {},
  });
  t.after(() => pool.shrink());

  // Trigger a refusal -> 1000ms backoff until time = 2000.
  pool.charge(175, () => true);
  await turn();
  assert.equal(spawns, 1);
  assert.equal(pool.activateBackoffMs, 1000);
  assert.equal(pool.nextSpawn, 2000);

  // prime() during activation backoff must NOT spawn.
  await pool.prime(2, 5000);
  assert.equal(spawns, 1, "prime() must not bypass active activation backoff");

  // Once backoff expires and activation succeeds, both activateBackoffMs and nextSpawn reset to 0.
  time = 2000;
  allowActivate = true;
  pool.charge(175, () => true);
  await turn();
  assert.equal(spawns, 2);
  assert.equal(pool.activateBackoffMs, 0);
  assert.equal(pool.nextSpawn, 0, "successful activation must clear nextSpawn");
});

test("throwing lost callback in drop() does not abort reset() or shrink() for remaining lanes", async () => {
  let throwLane0Post = false;
  const lane1Msgs = [];
  const lostCalls = [];
  const ports = [];
  const pool = new DecodePool({
    cap: 2,
    epoch: 1,
    byeAckMs: 0,
    spawn(_url, worker) {
      const p = {
        postMessage(m) {
          if (worker === 0 && throwLane0Post) throw new Error("port 0 detached");
          if (worker === 1) lane1Msgs.push(m.type);
        },
        terminate() {},
        close() {},
      };
      ports.push(p);
      return p;
    },
    activate: () => true,
    lost(w) {
      lostCalls.push(w);
      if (w === 0) throw new Error("lost(0) failed");
    },
  });

  await pool.start();
  ports[0].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();
  await pool.start();
  ports[1].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();

  // During reset(): lane 0 throws on postMessage -> drop(0) -> lost(0) throws -> lane 1 still gets reset.
  throwLane0Post = true;
  assert.doesNotThrow(() => pool.reset(2));
  assert.deepEqual(lostCalls, [0]);
  assert.equal(pool.lanes.has(1), true);
  assert.equal(lane1Msgs.at(-1), "reset", "lane 1 must still receive reset when lost(0) throws");

  // During shrink(): with a fresh 2-lane pool where lane 0 is first in Map order,
  // lost(0) throws -> lane 1 still gets reset + bye and lost(1) still runs.
  const shrinkLane1Msgs = [];
  const shrinkLost = [];
  const shrinkPorts = [];
  const pool2 = new DecodePool({
    cap: 2,
    epoch: 1,
    byeAckMs: 0,
    spawn(_url, worker) {
      const p = {
        postMessage(m) {
          if (worker === 1) shrinkLane1Msgs.push(m.type);
        },
        terminate() {},
        close() {},
      };
      shrinkPorts.push(p);
      return p;
    },
    activate: () => true,
    lost(w) {
      shrinkLost.push(w);
      if (w === 0) throw new Error("lost(0) failed during shrink");
    },
  });
  await pool2.start();
  shrinkPorts[0].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();
  await pool2.start();
  shrinkPorts[1].onmessage({ data: { type: "ready", epoch: 1 } });
  await turn();
  assert.doesNotThrow(() => pool2.shrink());
  assert.equal(pool2.lanes.size, 0);
  assert.deepEqual(shrinkLost, [0, 1], "lane 1 lost callback must still run when lost(0) throws");
  assert.deepEqual(shrinkLane1Msgs.slice(-2), ["reset", "bye"]);
});

// ---- Bounded transport fallback (#268) ----

// A decoder endpoint: answers `hello` with `ready` unless told to fail in a given way.
function decoderPort(behavior = "ready", log = []) {
  const port = {
    closed: 0,
    terminated: 0,
    close() { this.closed++; },
    terminate() { this.terminated++; },
    postMessage(msg) {
      log.push(msg.type);
      if (msg.type !== "hello") return;
      queueMicrotask(() => {
        if (behavior === "ready") this.onmessage?.({ data: { type: "ready", epoch: 1 } });
        else if (behavior === "import-error") this.onerror?.(new Event("error"));
        else if (behavior === "messageerror") this.onmessageerror?.(new Event("messageerror"));
        else if (behavior === "lost") this.onmessage?.({ data: { type: "lost", cause: "decoder ABI mismatch" } });
        // "silent": never answers (a lost port or a hung import).
      });
    },
  };
  return port;
}

function transportPool({ nested, bridge, ...opts }) {
  const calls = { nested: 0, bridge: 0 }, admitted = [], ports = [];
  const transport = (kind, behavior) => ({
    kind,
    spawn() {
      calls[kind]++;
      const b = typeof behavior === "function" ? behavior(calls[kind]) : behavior;
      if (b === "throw") throw new DOMException("Worker constructor is not allowed here", "SecurityError");
      if (b === "reject") return Promise.reject(new Error("decoder worker unavailable"));
      const port = decoderPort(b);
      ports.push(port);
      return port;
    },
  });
  const pool = new DecodePool({
    cap: 2,
    epoch: 1,
    startTimeoutMs: 20,
    transports: [transport("nested", nested), transport("bridge", bridge)],
    activate(w) { admitted.push(w); return true; },
    lost() {},
    ...opts,
  });
  return { pool, calls, admitted, ports };
}

test("nested Worker constructor throw falls back to the bridge once and remembers it", async (t) => {
  const h = transportPool({ nested: "throw", bridge: "ready" });
  t.after(() => h.pool.shrink());
  await h.pool.prime(1, 1000);
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 }, "one nested attempt, then the bridge in the same prime");
  assert.deepEqual(h.admitted, [0]);
  assert.equal(h.pool.transport, "bridge");
  assert.deepEqual(h.pool.transportState(), {
    transport: "bridge", proven: true, plannerOnly: false,
    failures: [{ transport: "nested", reason: "spawn: Worker constructor is not allowed here" }],
  });
  // Growth keeps using the remembered transport and never retries the nested constructor.
  await h.pool.prime(2, 1000);
  assert.deepEqual(h.calls, { nested: 1, bridge: 2 });
  assert.deepEqual(h.admitted, [0, 1]);
  assert.equal(h.pool.counters(0, 0).transport, "bridge");
});

for (const fault of ["import-error", "messageerror", "lost", "silent"]) {
  test(`nested startup ${fault} falls back to the bridge exactly once`, async (t) => {
    const h = transportPool({ nested: fault, bridge: "ready" });
    t.after(() => h.pool.shrink());
    await h.pool.prime(1, 1000);
    assert.deepEqual(h.calls, { nested: 1, bridge: 1 });
    assert.deepEqual(h.admitted, [0]);
    assert.equal(h.pool.transport, "bridge");
    assert.equal(h.pool.lanes.size, 1);
    const failed = h.ports[0];
    assert.equal(failed.closed + failed.terminated > 0, true, "the failed nested child is released");
    assert.equal(h.pool.transportState().failures[0].transport, "nested");
  });
}

test("nested and bridge startup failures leave the pool planner-only and it never respawns", async () => {
  const h = transportPool({ nested: "throw", bridge: "reject" });
  await h.pool.prime(2, 1000);
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 });
  assert.equal(h.pool.plannerOnly, true);
  assert.equal(h.pool.transport, "none");
  assert.deepEqual(h.pool.transportState().failures.map((f) => f.transport), ["nested", "bridge"]);
  // Neither priming, adaptive growth nor a direct start spawns anything again.
  await h.pool.prime(2, 1000);
  h.pool.charge(1000, () => true);
  let started;
  await h.pool.start((ok) => { started = ok; });
  await turn();
  assert.equal(started, false);
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 });
  assert.equal(h.pool.lanes.size, 0, "no leaked lanes");
  assert.equal(h.pool.routes.size, 0, "no leaked routes");
  assert.equal(h.pool.counters(0, 0).K, 0);
  // reset() and shrink() do not resurrect a failed transport within the session.
  h.pool.reset(2);
  h.pool.shrink();
  await h.pool.prime(1, 1000);
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 });
});

test("a silent bridge after a nested failure times out once, then stays planner-only", async () => {
  const h = transportPool({ nested: "import-error", bridge: "silent" });
  await h.pool.prime(1, 1000);
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 });
  assert.equal(h.pool.plannerOnly, true);
  assert.equal(h.pool.lanes.size, 0);
  // A late `ready` from the dropped bridge port is fenced: no admission, no lane.
  h.ports[1].onmessage?.({ data: { type: "ready", epoch: 1 } });
  await turn();
  assert.deepEqual(h.admitted, []);
  assert.equal(h.pool.lanes.size, 0);
});

test("a proven transport is kept: a crash after admission or a later failed start never switches", async (t) => {
  const h = transportPool({ nested: (n) => (n === 2 ? "throw" : "ready"), bridge: "ready" });
  t.after(() => h.pool.shrink());
  await h.pool.prime(1, 1000);
  assert.equal(h.pool.transport, "nested");
  // Admitted lane crashes.
  h.ports[0].onmessageerror();
  assert.equal(h.pool.lanes.size, 0);
  assert.equal(h.pool.transport, "nested");
  // The next start throws on the proven nested transport: still nested (retried later).
  await h.pool.prime(1, 1000);
  assert.equal(h.pool.transport, "nested");
  await h.pool.prime(1, 1000);
  assert.deepEqual(h.calls, { nested: 3, bridge: 0 });
  assert.deepEqual(h.admitted, [0, 0]);
});

test("memory-admission refusal backs off without counting as a transport failure", async (t) => {
  let time = 0;
  const h = transportPool({ nested: "ready", bridge: "ready", now: () => time, activate: () => false });
  t.after(() => h.pool.shrink());
  await h.pool.prime(1, 1000);
  assert.equal(h.pool.transport, "nested", "a decoder answered: the transport works");
  assert.equal(h.pool.transportState().proven, true);
  assert.equal(h.pool.activateBackoffMs, 1000);
  await h.pool.prime(1, 1000);
  assert.deepEqual(h.calls, { nested: 1, bridge: 0 }, "backoff suppresses respawn");
  time = 1001;
  await h.pool.prime(1, 1000);
  assert.deepEqual(h.calls, { nested: 2, bridge: 0 });
});

test("decodeWorkers: 0 never touches any transport", async () => {
  const h = transportPool({ nested: "throw", bridge: "throw", cap: 0 });
  await h.pool.prime(4, 1000);
  h.pool.charge(1000, () => true);
  await turn();
  assert.deepEqual(h.calls, { nested: 0, bridge: 0 });
  assert.equal(h.pool.plannerOnly, false);
});

test("an explicit spawn (no transports) keeps retrying a failed start", async () => {
  let spawns = 0;
  const pool = new DecodePool({
    cap: 1, epoch: 1, startTimeoutMs: 20,
    spawn() { spawns++; throw new Error("factory failed"); },
    activate: () => true, lost() {},
  });
  await pool.prime(1, 1000);
  await pool.prime(1, 1000);
  assert.equal(spawns, 2);
  assert.equal(pool.transport, "spawn");
  assert.equal(pool.plannerOnly, false);
});

test("equal prime and lane deadlines: a hung nested worker still falls back to the bridge", async (t) => {
  // prime() and each lane share one 20 ms deadline; the nested child never answers.
  const h = transportPool({ nested: "silent", bridge: "ready", startTimeoutMs: 20 });
  t.after(() => h.pool.shrink());
  await h.pool.prime(1, 20);
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 }, "the bridge is attempted inside the same prime");
  assert.deepEqual(h.admitted, [0]);
  assert.equal(h.pool.transport, "bridge");
  assert.equal(h.pool.transportState().proven, true);
  assert.deepEqual(h.pool.transportState().failures, [{ transport: "nested", reason: "start timeout" }]);
  assert.ok(h.ports[0].closed + h.ports[0].terminated > 0, "the hung nested child is released");
});

test("equal prime and lane deadlines: a hung bridge gets its own bounded window, then planner-only", async () => {
  const h = transportPool({ nested: "silent", bridge: "silent", startTimeoutMs: 20 });
  const t0 = performance.now();
  await h.pool.prime(1, 20);
  const elapsed = performance.now() - t0;
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 });
  assert.equal(h.pool.plannerOnly, true);
  assert.equal(h.pool.lanes.size, 0);
  assert.ok(elapsed >= 30, `the bridge had its own deadline (${elapsed.toFixed(1)} ms)`);
  assert.ok(elapsed < 1000, `startup stays bounded (${elapsed.toFixed(1)} ms)`);
  assert.deepEqual(h.pool.transportState().failures.map((f) => f.transport), ["nested", "bridge"]);
});

test("a prime deadline shorter than the lane deadline still tries the bridge once", async (t) => {
  const h = transportPool({ nested: "silent", bridge: "ready", startTimeoutMs: 5000 });
  t.after(() => h.pool.shrink());
  await h.pool.prime(1, 20);
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 });
  assert.deepEqual(h.admitted, [0]);
  assert.equal(h.pool.transport, "bridge");
});

for (const fault of ["throw", "reject", "import-error", "silent"]) {
  test(`adaptive growth (charge) falls back to the bridge at once after a nested ${fault}`, async (t) => {
    const h = transportPool({ nested: fault, bridge: "ready", cap: 1 });
    t.after(() => h.pool.shrink());
    h.pool.charge(200, () => true);
    // A throwing constructor drops its lane synchronously; the others are still starting.
    if (fault !== "throw") assert.equal(h.pool.lanes.size, 1, "the nested lane starts synchronously");
    const deadline = Date.now() + 1000;
    while (!h.admitted.length && Date.now() < deadline) await new Promise((r) => setTimeout(r, 2));
    assert.deepEqual(h.calls, { nested: 1, bridge: 1 }, "one nested attempt, then the bridge, without another charge");
    assert.deepEqual(h.admitted, [0]);
    assert.equal(h.pool.transport, "bridge");
    assert.equal(h.pool.transportState().proven, true);
    assert.equal(h.pool.lanes.size, 1);
  });
}

test("adaptive growth with both transports failing ends planner-only after one attempt each", async () => {
  const h = transportPool({ nested: "throw", bridge: "throw", cap: 1 });
  h.pool.charge(200, () => true);
  await turn();
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 });
  assert.equal(h.pool.plannerOnly, true);
  assert.equal(h.pool.lanes.size, 0);
  h.pool.nextSpawn = 0;
  h.pool.charge(200, () => true);
  await turn();
  assert.deepEqual(h.calls, { nested: 1, bridge: 1 }, "no respawn once planner-only");
});

test("decoder disk-cache diagnostics after an async flush and a clear ack replace the lane's", async (t) => {
  const posted = [];
  let port;
  const pool = new DecodePool({
    cap: 1,
    epoch: 1,
    spawn() {
      port = {
        postMessage(msg) {
          posted.push(msg);
          if (msg.type === "hello") queueMicrotask(() => this.onmessage({ data: { type: "ready", epoch: 1 } }));
          if (msg.type === "clearDiskCache") {
            queueMicrotask(() => this.onmessage({
              data: { type: "diskCacheCleared", seq: msg.seq, epoch: 1, l2: { backend: "idb", l2Hits: 0, lastClear: { segments: 2, removed: 2, retained: 0 } } },
            }));
          }
        },
      };
      return port;
    },
    activate: () => true,
    lost() {},
  });
  t.after(() => pool.shrink());
  await pool.prime(1, 1000);
  assert.deepEqual(pool.l2Diagnostics(), []);
  port.onmessage({ data: { type: "diskCacheDiagnostics", epoch: 1, l2: { backend: "opfs", l2WriteDrops: 1, l2QuotaDrops: 1 } } });
  await turn();
  assert.deepEqual(pool.l2Diagnostics(), [{ worker: 0, backend: "opfs", l2WriteDrops: 1, l2QuotaDrops: 1 }]);
  await pool.clearDiskCache(1000);
  assert.deepEqual(pool.l2Diagnostics(), [
    { worker: 0, backend: "idb", l2Hits: 0, lastClear: { segments: 2, removed: 2, retained: 0 } },
  ]);
});
