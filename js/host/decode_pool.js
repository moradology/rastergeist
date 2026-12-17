// Rust assigns each descriptor. This class owns the transports and their lifetimes.
const TIMED_OUT = Symbol("start timeout");

export function decodeWorkerCap({ hardwareConcurrency = 2, mobile, coarse, deviceMemory } = {}) {
  if (hardwareConcurrency <= 2 || (deviceMemory != null && deviceMemory <= 2)) return 0;
  return Math.max(
    0,
    Math.min(mobile || (coarse && (deviceMemory ?? 4) <= 4) ? 2 : 4, Math.floor(hardwareConcurrency) - 2)
  );
}

export class DecodePool {
  constructor({
    module,
    // The planner passes `spawn` (and `url` only for a decodeWorkerUrl override); the
    // static default decoder Worker lives in worker.js configureDecoders() (#259).
    url = null,
    cap,
    epoch,
    spawn = (url) => new Worker(url, { type: "module" }),
    transports = null,
    activate,
    lost,
    consume,
    busy = () => false,
    auth = null,
    // Unsequenced control messages (active origin `cooldown`s) a newly admitted lane starts with.
    seed = () => [],
    budget = 2 << 20,
    slabs = 2,
    slabBytes = 128 << 10,
    windowRows = 64,
    caps = {},
    diskCache = "off",
    diskCacheBytes = 256 << 20,
    now = () => performance.now(),
    idleMs = 60000,
    byeAckMs = 350,
    startTimeoutMs = 5000,
  }) {
    Object.assign(this, {
      module,
      url,
      cap,
      epoch,
      spawn,
      activate,
      lost,
      consume,
      busy,
      auth,
      seed,
      budget,
      slabs,
      slabBytes,
      windowRows,
      caps,
      diskCache,
      diskCacheBytes,
      now,
      idleMs,
      byeAckMs,
      startTimeoutMs,
    });
    this.lanes = new Map();
    this.routes = new Map();
    this.samples = [];
    this.nextSpawn = 0;
    this.activateBackoffMs = 0;
    this.loadMs = 0;
    this.firstSample = 0;
    this.priming = null;
    this.timer = null;
    this.generation = 0;
    this.clearSeq = 0;
    this.l2Retired = { l2Hits: 0, l2BytesServed: 0, l2Misses: 0, l2Corruptions: 0, backend: "off" };
    // Bounded startup: `transports` is an ordered fallback chain of { kind, spawn } (nested
    // Worker, then the UI-thread MessagePort bridge). A lane that fails before its `ready` on
    // a transport that has never admitted one moves the pool to the next transport, once; past
    // the last the pool stays planner-only and never spawns again. The first transport to
    // deliver a `ready` is remembered for the session. Without `transports`, `spawn` is the
    // only transport and a failed start is simply retried (explicit factories).
    this.transports = Array.isArray(transports) && transports.length ? transports : null;
    this.transportIndex = 0;
    this.transportProven = false;
    this.transportFailures = [];
  }

  /** The active transport's kind: "spawn" (unbounded), a `transports` kind, or "none" (planner-only). */
  get transport() {
    if (!this.transports) return "spawn";
    return this.transports[this.transportIndex]?.kind ?? "none";
  }

  /** Every transport failed to start a decoder: the planner decodes on its own for the session. */
  get plannerOnly() {
    return Boolean(this.transports) && this.transportIndex >= this.transports.length;
  }

  transportState() {
    return {
      transport: this.transport,
      proven: this.transportProven,
      plannerOnly: this.plannerOnly,
      failures: this.transportFailures.map((f) => ({ ...f })),
    };
  }

  // A lane failed: a crash once admitted, a startup failure before. Only a startup failure on
  // an unproven transport advances the fallback chain, and only from the transport it used.
  fail(lane, reason) {
    if (this.lanes.get(lane.worker) !== lane) return;
    const startup = !lane.ready;
    this.drop(lane);
    if (!startup || !this.transports || this.transportProven || lane.transport !== this.transportIndex) return;
    this.transportFailures.push({ transport: this.transport, reason });
    this.transportIndex++;
  }

  charge(ms, backlog) {
    if (!(ms > 0) || this.lanes.size >= this.cap || this.priming || this.plannerOnly) return;
    if ([...this.lanes.values()].some((l) => !l.ready)) return;
    const t = this.now();
    if (t < this.nextSpawn) return;
    this.samples.push([t, ms]);
    this.loadMs += ms;
    while (this.samples[this.firstSample]?.[0] <= t - 500) this.loadMs -= this.samples[this.firstSample++][1];
    if (this.firstSample > 256 && this.firstSample > this.samples.length / 2) {
      this.samples = this.samples.slice(this.firstSample);
      this.firstSample = 0;
    }
    if (this.loadMs < 175 || !backlog()) return;
    this.nextSpawn = t + 500;
    this.clearLoad();
    // Each attempt is bounded by its lane's own `startTimeoutMs`.
    void this.launch(null);
  }

  // A startup deadline per transport, shared by every attempt on it and armed afresh when the
  // fallback chain advances: a fallback transport always gets its own full, bounded window
  // even when the deadline that failed the previous transport was this one.
  startDeadline(ms) {
    let timer = null,
      armedFor = -1,
      expired = null;
    return {
      race: (ready, transport) => {
        if (!(ms > 0)) return ready;
        if (armedFor !== transport) {
          clearTimeout(timer);
          armedFor = transport;
          expired = new Promise((resolve) => {
            timer = setTimeout(() => resolve(TIMED_OUT), ms);
            timer.unref?.();
          });
        }
        return Promise.race([ready, expired]);
      },
      clear: () => clearTimeout(timer),
    };
  }

  // Bring up one decoder: wait for a lane already starting, or start one on the active
  // transport. A startup failure (or `deadline` expiry) on an unproven transport advances the
  // chain and the next transport is tried at once; the chain is finite and only advances, so
  // this is bounded by its length. Both adaptive growth (`charge`) and `prime` use it.
  // Resolves true once a lane is admitted.
  async launch(deadline, gen = this.generation) {
    while (this.generation === gen && !this.plannerOnly) {
      const pending = [...this.lanes.values()].find((l) => !l.ready);
      const transport = pending ? pending.transport : this.transportIndex;
      const ready = pending
        ? pending.readyPromise
        : new Promise((resolve) => {
            void this.start(resolve);
          });
      const ok = deadline ? await deadline.race(ready, transport) : await ready;
      if (ok === TIMED_OUT) {
        for (const l of [...this.lanes.values()]) {
          if (!l.ready) this.fail(l, "start timeout");
        }
      } else if (ok) {
        return true;
      }
      // Fall back only when this attempt's failure moved the chain off its transport.
      if (this.transportIndex === transport) return false;
    }
    return false;
  }

  clearLoad() {
    this.samples.length = this.firstSample = this.loadMs = 0;
  }

  readyCount() {
    let n = 0;
    for (const l of this.lanes.values()) if (l.ready) n++;
    return n;
  }

  // Activation requires consecutive lane IDs. Start the next lane only
  // after its predecessor is admitted. Never block startup on a slow worker.
  prime(count, timeoutMs = 5000) {
    const target = Math.min(count, this.cap);
    if (!target || this.plannerOnly || this.readyCount() >= target) return Promise.resolve();
    const hasPending = [...this.lanes.values()].some((l) => !l.ready);
    if (!hasPending && this.activateBackoffMs > 0 && this.now() < this.nextSpawn) return Promise.resolve();
    if (this.priming && this.primingGen === this.generation) {
      this.primeTarget = Math.max(this.primeTarget ?? 0, target);
      return this.priming;
    }
    this.clearLoad();
    const gen = this.generation;
    this.primingGen = gen;
    this.primeTarget = target;
    let run;
    run = (async () => {
      // `timeoutMs` bounds startup on each transport; a fallback gets a window of its own.
      const deadline = this.startDeadline(timeoutMs);
      try {
        while (this.generation === gen && this.readyCount() < this.primeTarget) {
          const pending = [...this.lanes.values()].some((l) => !l.ready);
          if (!pending && this.activateBackoffMs > 0 && this.now() < this.nextSpawn) break;
          if (!(await this.launch(deadline, gen))) break;
        }
      } finally {
        deadline.clear();
        if (this.priming === run) {
          this.priming = null;
          this.primeTarget = 0;
        }
      }
    })();
    this.priming = run;
    return run;
  }

  async start(onReady) {
    if (this.lanes.size >= this.cap || this.plannerOnly) {
      onReady?.(false);
      return;
    }
    let worker = 0;
    while (this.lanes.has(worker)) worker++;
    let resolveReady;
    const readyPromise = new Promise((resolve) => {
      resolveReady = resolve;
    });
    const spawnAbort = new AbortController();
    const lane = {
      worker,
      generation: this.generation,
      onReady,
      readyPromise,
      resolveReady,
      port: null,
      ready: false,
      held: 0,
      queue: Promise.resolve(),
      clearWaiters: new Map(),
      startTimer: null,
      spawnAbort,
      transport: this.transportIndex,
    };
    this.lanes.set(worker, lane);
    if (this.startTimeoutMs > 0) {
      lane.startTimer = setTimeout(() => {
        if (this.lanes.get(worker) === lane && !lane.ready) this.fail(lane, "start timeout");
      }, this.startTimeoutMs);
      lane.startTimer.unref?.();
    }
    try {
      const spawn = this.transports ? this.transports[lane.transport].spawn : this.spawn;
      const port = await spawn(this.url, worker, spawnAbort.signal);
      lane.spawnAbort = null;
      if (this.lanes.get(worker) !== lane || lane.generation !== this.generation) {
        this.closePort(port);
        this.drop(lane);
        return;
      }
      lane.port = port;
      lane.started = this.now();
      port.onerror = () => this.fail(lane, "error");
      port.onmessageerror = () => this.fail(lane, "messageerror");
      port.onmessage = ({ data }) => {
        if (data?.type === "lost") {
          this.fail(lane, "lost");
          return;
        }
        // Request preparation (signing, 401/403 refresh) bypasses the serialized strip queue:
        // a slow signer must never hold back slab returns, cancellations or other fetches.
        if (data?.type === "auth") {
          const reply = (m) => {
            if (this.lanes.get(worker) !== lane) return;
            try { lane.port?.postMessage(m); } catch {}
          };
          if (this.auth) {
            try { this.auth(data, reply, lane); } catch { reply({ type: "authReply", id: data.id, ok: false, error: { name: "RequestRejectedError", code: "provider-error", message: "Request rejected" } }); }
          } else {
            reply({ type: "authReply", id: data.id, ok: false, error: { name: "RequestRejectedError", code: "no-scope", message: "Request rejected: no access scope" } });
          }
          return;
        }
        if ((data?.type === "strip" || data?.type === "tee") && !data.jumbo) lane.held++;
        lane.queue = lane.queue.then(() => this.receive(lane, data)).catch(() => this.fail(lane, "receive"));
      };
      port.start?.();
      const slabs = Array.from({ length: this.slabs }, () => new ArrayBuffer(this.slabBytes));
      port.postMessage(
        {
          type: "hello",
          worker,
          epoch: this.epoch,
          module: this.module,
          budget: this.budget,
          slabBytes: this.slabBytes,
          windowRows: this.windowRows,
          caps: this.caps,
          diskCache: this.diskCache,
          diskCacheBytes: this.diskCacheBytes,
          timeOrigin: performance.timeOrigin,
          slabs,
        },
        slabs
      );
    } catch (e) {
      this.fail(lane, "spawn: " + (e?.message ?? String(e)));
    }
  }

  async receive(lane, m) {
    const current = () => this.lanes.get(lane.worker) === lane;
    const fresh = () => current() && m.epoch === this.epoch;
    try {
      if (!current()) return;
      // A decoder's disk-cache state after an async flush or a clear (the acked outcome).
      if (m.type === "diskCacheDiagnostics") {
        if (m.l2) lane.l2 = m.l2;
        return;
      }
      if (m.type === "diskCacheCleared") {
        if (m.l2) lane.l2 = m.l2;
        const waiter = lane.clearWaiters?.get(m.seq);
        if (waiter) {
          lane.clearWaiters.delete(m.seq);
          if (m.error) waiter.reject(new Error(m.error));
          else waiter.resolve();
        }
        return;
      }
      if (m.type === "ready") {
        if (!current() || lane.ready || lane.generation !== this.generation) {
          if (!lane.ready) this.drop(lane);
          return;
        }
        // A decoder answered over this transport: it is the session's from now on.
        if (this.transports && lane.transport === this.transportIndex) this.transportProven = true;
        lane.memBytes = m.memBytes;
        lane.startupMs = this.now() - lane.started;
        lane.caps = m.caps;
        if (!this.activate(lane.worker, this.budget, this.slabBytes, this.slabs, this.windowRows)) {
          this.activateBackoffMs = this.activateBackoffMs ? Math.min(30000, this.activateBackoffMs * 2) : 1000;
          this.nextSpawn = Math.max(this.nextSpawn, this.now() + this.activateBackoffMs);
          this.drop(lane);
          return;
        }
        this.activateBackoffMs = 0;
        this.nextSpawn = 0;
        clearTimeout(lane.startTimer);
        lane.startTimer = null;
        lane.ready = true;
        try {
          for (const msg of this.seed()) lane.port?.postMessage(msg);
        } catch {}
        const onReady = lane.onReady;
        lane.onReady = undefined;
        lane.resolveReady?.(true);
        lane.resolveReady = undefined;
        onReady?.(true);
        this.armIdle();
        return;
      }
      const route = this.routes.get(m.fetchId);
      if (route?.lane !== lane || route.epoch !== m.epoch) return;
      if (m.type === "cancelled") {
        if (m.l2) lane.l2 = m.l2;
        await this.consume(m, route, fresh);
        this.routes.delete(m.fetchId);
      } else if (fresh() && !route.cancelled) {
        if (m.l2) lane.l2 = m.l2;
        await this.consume(m, route, () => fresh() && !route.cancelled);
        if (m.type === "end") {
          lane.memBytes = m.memBytes;
          lane.peakUsed = m.peakUsed;
          if (!route.cancelled) this.routes.delete(m.fetchId);
        }
      }
    } finally {
      if (current() && (m.type === "end" || m.type === "cancelled")) this.armIdle();
      if ((m.type === "strip" || m.type === "tee") && !m.jumbo) this.returnSlab(lane, m.slab);
    }
  }
  /** Post an unsequenced control message (e.g. an origin `cooldown`) to every live lane. */
  broadcast(message) {
    for (const lane of this.lanes.values()) {
      try { lane.port?.postMessage(message); } catch {}
    }
  }
  counters(plannerBudget, peakPlanner) {
    const ready = [...this.lanes.values()].filter((l) => l.ready);
    return {
      M: plannerBudget + ready.length * this.budget,
      M_p: plannerBudget,
      M_d: this.budget,
      K: ready.length,
      transport: this.transport,
      peakPlanner,
      peakWorkers: ready.map((l) => l.peakUsed ?? 0),
      workers: ready.map(({ worker, startupMs, memBytes, held, caps }) => ({
        worker,
        startupMs,
        memBytes,
        held,
        caps,
      })),
    };
  }
  l2Stats() {
    let l2Hits = this.l2Retired.l2Hits;
    let l2BytesServed = this.l2Retired.l2BytesServed;
    let l2Misses = this.l2Retired.l2Misses;
    let l2Corruptions = this.l2Retired.l2Corruptions;
    let backend = this.l2Retired.backend;
    for (const lane of this.lanes.values()) {
      if (!lane.l2) continue;
      l2Hits += lane.l2.l2Hits ?? 0;
      l2BytesServed += lane.l2.l2BytesServed ?? 0;
      l2Misses += lane.l2.l2Misses ?? 0;
      l2Corruptions += lane.l2.l2Corruptions ?? 0;
      if (backend === "off" && lane.l2.backend && lane.l2.backend !== "off") backend = lane.l2.backend;
    }
    return { l2Hits, l2BytesServed, l2Misses, l2Corruptions, backend };
  }
  /** Fence a closed access scope in every lane: pins dropped, in-flight fetches cancelled, no late writes. */
  closeScope(scopeId) {
    for (const lane of this.lanes.values()) {
      try { lane.port?.postMessage({ type: "closeScope", scopeId }); } catch {}
    }
  }
  /** Each live decoder's latest disk-cache diagnostics (its `createSyncAccessHandle` writer). */
  l2Diagnostics() {
    const out = [];
    for (const lane of this.lanes.values()) if (lane.l2) out.push({ worker: lane.worker, ...lane.l2 });
    return out;
  }
  async clearDiskCache(timeoutMs = 5000) {
    this.l2Retired = { l2Hits: 0, l2BytesServed: 0, l2Misses: 0, l2Corruptions: 0, backend: "off" };
    const seq = ++this.clearSeq;
    const waits = [];
    const tracked = [];
    for (const lane of this.lanes.values()) {
      lane.l2 = null;
      if (!lane.port) continue;
      let resolve, reject;
      const p = new Promise((res, rej) => {
        resolve = res;
        reject = rej;
      });
      lane.clearWaiters.set(seq, { resolve, reject });
      tracked.push(lane);
      waits.push(p);
      try {
        lane.port.postMessage({ type: "clearDiskCache", seq, epoch: this.epoch });
      } catch (e) {
        lane.clearWaiters.delete(seq);
        reject(e instanceof Error ? e : new Error(String(e)));
      }
    }
    if (!waits.length) return;
    let timer;
    try {
      const all = Promise.all(waits);
      if (timeoutMs > 0) {
        all.catch(() => {});
        const timeout = new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error("decode worker disk cache clear timed out")), timeoutMs);
          timer.unref?.();
        });
        await Promise.race([all, timeout]);
      } else {
        await all;
      }
    } finally {
      clearTimeout(timer);
      for (const lane of tracked) lane.clearWaiters.delete(seq);
    }
  }
  returnSlab(lane, slab) {
    lane.held--;
    if (lane.port) lane.port.postMessage({ type: "credit", epoch: this.epoch, slabs: [slab] }, [slab]);
  }
  dispatch(rec, options) {
    const lane = this.lanes.get(rec.worker);
    if (!lane?.ready || rec.epoch !== this.epoch) throw new Error("inactive decode lane");
    for (const table of rec.tables)
      lane.port.postMessage({ type: "tables", epoch: rec.epoch, ...table }, [table.bytes]);
    // `stamp` (the render this read is for) stays on the planner with the route.
    const { onHttpGet, stamp, ...fetchOptions } = options;
    const desc = rec.blob.buffer;
    this.routes.set(rec.fetchId, {
      lane,
      epoch: rec.epoch,
      source: rec.source,
      url: fetchOptions.url,
      cursor: new DataView(desc).getBigUint64(24, true),
      onHttpGet,
      stamp,
      httpCounted: false,
    });
    lane.port.postMessage({ type: "fetch", fetchId: rec.fetchId, epoch: rec.epoch, desc, ...fetchOptions }, [
      desc,
    ]);
    this.armIdle();
  }
  extend(rec) {
    this.lanes.get(rec.worker)?.port?.postMessage({ ...rec, type: "extend" });
  }
  cancel(fetchId) {
    const r = this.routes.get(fetchId);
    if (r && !r.cancelled) {
      r.cancelled = true;
      try {
        r.lane.port?.postMessage({ type: "cancel", epoch: r.epoch, fetchId });
      } catch {
        this.drop(r.lane);
      }
    }
  }
  reset(epoch) {
    this.epoch = epoch;
    this.generation++;
    this.priming = null;
    this.primeTarget = 0;
    this.activateBackoffMs = 0;
    this.nextSpawn = 0;
    this.clearLoad();
    for (const id of [...this.routes.keys()]) this.cancel(id);
    for (const l of [...this.lanes.values()]) {
      if (!l.ready) {
        this.drop(l);
      } else {
        try {
          l.port?.postMessage({ type: "reset", epoch });
        } catch {
          this.drop(l);
        }
      }
    }
  }
  armIdle() {
    clearTimeout(this.timer);
    this.timer = null;
    if (!this.lanes.size) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      const starting = Boolean(this.priming) || [...this.lanes.values()].some((l) => !l.ready);
      if (!this.busy() && !this.routes.size && !starting) this.shrink();
      else this.armIdle();
    }, this.idleMs);
    this.timer.unref?.();
  }
  closePort(port, { graceful = false } = {}) {
    const waitAck = graceful && this.byeAckMs > 0;
    let finished = false;
    let timer;
    const finish = () => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      if (waitAck) {
        try {
          port.onmessage = () => {};
          port.onerror = null;
          port.onmessageerror = null;
        } catch {}
      }
      try {
        port.terminate?.();
      } catch {}
      try {
        port.close?.();
      } catch {}
    };
    if (waitAck) {
      port.onerror = port.onmessageerror = finish;
      port.onmessage = ({ data }) => {
        if (data?.type === "byeAck") finish();
      };
    }
    try {
      port.postMessage({ type: "reset", epoch: this.epoch });
      port.postMessage({ type: "bye", epoch: this.epoch });
    } catch {
      finish();
      return;
    }
    if (finished || !waitAck) {
      finish();
      return;
    }
    timer = setTimeout(finish, this.byeAckMs);
    timer.unref?.();
  }
  drop(lane, { graceful = false } = {}) {
    if (this.lanes.get(lane.worker) !== lane) return;
    clearTimeout(lane.startTimer);
    lane.startTimer = null;
    if (lane.spawnAbort) {
      const ctrl = lane.spawnAbort;
      lane.spawnAbort = null;
      if (!ctrl.signal.aborted) ctrl.abort();
    }
    if (lane.l2) {
      this.l2Retired.l2Hits += lane.l2.l2Hits ?? 0;
      this.l2Retired.l2BytesServed += lane.l2.l2BytesServed ?? 0;
      this.l2Retired.l2Misses += lane.l2.l2Misses ?? 0;
      this.l2Retired.l2Corruptions += lane.l2.l2Corruptions ?? 0;
      if (this.l2Retired.backend === "off" && lane.l2.backend && lane.l2.backend !== "off") {
        this.l2Retired.backend = lane.l2.backend;
      }
      lane.l2 = null;
    }
    this.lanes.delete(lane.worker);
    if (!this.lanes.size) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (lane.clearWaiters) {
      for (const waiter of lane.clearWaiters.values()) {
        waiter.reject(new Error("decode worker lost during disk cache clear"));
      }
      lane.clearWaiters.clear();
    }
    const onReady = lane.onReady;
    lane.onReady = undefined;
    lane.resolveReady?.(false);
    lane.resolveReady = undefined;
    onReady?.(false);
    for (const [id, route] of this.routes) if (route.lane === lane) this.routes.delete(id);
    if (lane.port) {
      const p = lane.port;
      lane.port = null;
      try {
        this.closePort(p, { graceful });
      } finally {
        if (lane.ready) {
          try {
            this.lost?.(lane.worker);
          } catch {}
        }
      }
    }
  }
  shrink() {
    this.generation++;
    clearTimeout(this.timer);
    this.timer = null;
    for (const l of [...this.lanes.values()]) {
      try {
        this.drop(l, { graceful: l.ready });
      } catch {
        // Keep tearing down remaining lanes even if one lane's lost callback throws.
      }
    }
  }
}

/** The UI thread only constructs the Worker and hands off the two endpoints. */
export class DecodeWorkerBridge {
  constructor(options) {
    const factory = options.decodeWorkerFactory;
    // The planner only sends a URL for a decodeWorkerUrl override. The default branch must
    // stay a literal `new Worker(new URL(...), { type: "module" })` so bundlers emit it (#259);
    // custom factories still receive a URL (String() keeps it from being a bundler asset).
    this.factory = factory
      ? (url) => factory(url ?? new URL("./decode_worker.js", String(import.meta.url)).href)
      : (url) => url
        ? new Worker(url, { type: "module" })
        : new Worker(new URL("./decode_worker.js", import.meta.url), { type: "module" });
    this.workers = new Map();
    this.options = {};
    if (options.decodeWorkers != null) this.options.decodeWorkers = options.decodeWorkers;
    if (options.decoders) this.options.decoders = options.decoders;
    if (options.decodeWorkerUrl) {
      this.options.decodeWorkerUrl = new URL(
        options.decodeWorkerUrl,
        globalThis.location?.href ?? import.meta.url
      ).href;
    }
    if (options.decodeWorkerFactory) this.options.mainDecodeWorkers = true;
  }
  handle(m, planner) {
    if (m.type === "releaseDecodePort") {
      this.workers.get(m.token)?.terminate();
      this.workers.delete(m.token);
      return true;
    }
    if (m.type !== "requestDecodePort") return false;
    const { port1, port2 } = new MessageChannel();
    let worker;
    try {
      worker = this.factory(m.url);
      this.workers.set(m.token, worker);
      worker.onerror = worker.onmessageerror = () =>
        planner.postMessage({ type: "decodePortLost", token: m.token });
      worker.postMessage({ type: "decodePort", port: port2 }, [port2]);
      planner.postMessage({ type: "decodePorts", token: m.token, ports: [port1] }, [port1]);
    } catch {
      worker?.terminate();
      this.workers.delete(m.token);
      port1.close();
      port2.close();
      planner.postMessage({ type: "decodePorts", token: m.token, ports: [] });
    }
    return true;
  }
  close() {
    for (const w of this.workers.values()) w.terminate();
    this.workers.clear();
  }
}
