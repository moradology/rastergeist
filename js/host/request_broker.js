// Worker side of the request hooks (see request_context.js).
//
// The planner owns a `RequestAgent`: the scope's routes (wire form, no functions) plus the
// MessagePort to the caller-thread broker (`RequestContext.openBroker`). Requests on a route
// without `transformRequest` are prepared here from the route's static headers (zero round
// trips); hooked routes ask the broker, keyed by (scopeId, workerGen, requestId, fetchId,
// attempt), with a finite deadline and their own AbortController. 401/403 refreshes are
// single-flighted per (route, credential generation[, object]) here first and again on the caller
// thread, so sixteen stale reads cost one provider call.
//
// Decode workers never talk to the caller thread: they ask the planner over their lane port
// (`decoderRequests`), handled by `RequestAgent.serveDecoder` outside the lane's serialized
// strip queue, so a slow signer never blocks slab returns or cancellations.

import { OriginCooldowns } from "./fetch_timing.mjs";
import {
  PROVIDER_TIMEOUT_MS, RequestContextClosedError, RequestRejectedError, authorizedFetch, checkTarget, findRoute,
  objectKey, requestFields, rpcError,
} from "./request_context.js";

const GRACE_MS = 1000;

function abortError(signal) {
  return signal?.reason ?? new RequestRejectedError("aborted", "Request aborted");
}

/** Planner-side agent for one access scope. */
export class RequestAgent {
  constructor({ scope, port = null, workerGen = 1 } = {}) {
    this.scopeId = scope?.scopeId ?? null;
    this.routes = scope?.routes ?? [];
    this.timeoutMs = scope?.providerTimeoutMs ?? PROVIDER_TIMEOUT_MS;
    this.workerGen = workerGen;
    this.port = port;
    this.closed = false;
    this.nextId = 1;
    this.pending = new Map();
    this.refreshes = new Map();
    // One cooldown per origin of this scope, shared with every decoder lane (`broadcast`) and,
    // through the broker, with the caller thread and every other planner of the scope.
    this.cooldowns = new OriginCooldowns();
    this.broadcast = null;
    this.cooldowns.onNote = (origin, until, status) => {
      this.broadcast?.({ type: "cooldown", origin, until, status });
      if (this.closed || !this.port) return;
      try {
        this.port.postMessage({ type: "cooldown", key: { scopeId: this.scopeId, workerGen: this.workerGen }, origin, until, status });
      } catch {}
    };
    // Current static headers and credential generation per route (updated by the broker).
    this.state = new Map(this.routes.map((r) => [r.id, {
      headers: r.headers ?? null, gen: r.gen ?? 1, expiresAtMs: r.expiresAtMs ?? null,
      objectGens: new Map(Object.entries(r.objectGens ?? {}).filter(([, g]) => Number.isInteger(g) && g > 0)),
    }]));
    if (port) {
      port.onmessage = ({ data }) => this.receive(data);
      port.start?.();
      port.unref?.();
    }
  }

  /** The protected route owning `url` for `kind`, or null (public and unrouted need no agent). */
  route(url, kind) {
    const route = findRoute(this.routes, url, kind);
    return route && route.access === "protected" ? route : null;
  }

  /** The route (public or protected) owning `url` for `kind`: its `http` policy applies. */
  anyRoute(url, kind) {
    return findRoute(this.routes, url, kind);
  }

  /** True when speculative reads may spend this URL's credentials (protected routes opt in). */
  allowsPrefetch(url) {
    const route = findRoute(this.routes, url, "raster");
    return !route || route.access !== "protected" || route.prefetch === true;
  }

  receive(m) {
    if (!m || typeof m !== "object") return;
    if (m.type === "routeState") {
      this.applyState(m);
      return;
    }
    if (m.type === "cooldown") {
      // Another reader of this scope was throttled: pause the origin here and in every lane,
      // without echoing it back to the broker.
      if (typeof m.origin === "string" && Number.isFinite(m.until) &&
          this.cooldowns.note(m.origin, m.until, m.status, true)) {
        this.broadcast?.({ type: "cooldown", origin: m.origin, until: m.until, status: m.status });
      }
      return;
    }
    const entry = this.pending.get(m.requestId);
    if (!entry) return;
    this.pending.delete(m.requestId);
    if (m.state) this.applyState(m.state);
    if (m.type === "prepared") entry.resolve(m.prepared);
    else if (m.type === "refreshed") entry.resolve(m.verdict === "retry" ? "retry" : "deny");
    else entry.reject(rpcError(m.error));
  }

  applyState(m) {
    const st = this.state.get(m.routeId);
    if (!st) return;
    if (m.gen >= st.gen) {
      if (m.gen > st.gen) st.objectGens.clear();
      st.headers = m.headers ?? null;
      st.gen = m.gen;
      st.expiresAtMs = m.expiresAtMs ?? null;
    }
    if (m.objectKey) st.objectGens.set(m.objectKey, Math.max(st.objectGens.get(m.objectKey) ?? 0, m.objectGen ?? 0));
  }

  genOf(route, url) {
    const st = this.state.get(route.id);
    return route.refreshScope === "object" ? `${st.gen}.${st.objectGens.get(objectKey(url)) ?? 0}` : `${st.gen}`;
  }

  rpc(type, body, { signal, fetchId = 0, attempt = 0 } = {}) {
    if (this.closed) return Promise.reject(new RequestContextClosedError());
    if (!this.port) return Promise.reject(new RequestRejectedError("no-broker", "Request rejected: no request broker"));
    if (signal?.aborted) return Promise.reject(abortError(signal));
    const requestId = this.nextId++;
    const key = { scopeId: this.scopeId, workerGen: this.workerGen, requestId, fetchId: String(fetchId), attempt };
    return new Promise((resolve, reject) => {
      let timer = null;
      const done = () => {
        clearTimeout(timer);
        signal?.removeEventListener("abort", onAbort);
        this.pending.delete(requestId);
      };
      const onAbort = () => {
        done();
        try { this.port.postMessage({ type: "cancel", requestId }); } catch {}
        reject(abortError(signal));
      };
      // The caller thread enforces the provider deadline; this one bounds a wedged caller thread.
      timer = setTimeout(() => {
        done();
        try { this.port.postMessage({ type: "cancel", requestId }); } catch {}
        reject(new RequestRejectedError("provider-timeout", `Request rejected: credential provider timed out after ${this.timeoutMs} ms`));
      }, this.timeoutMs + GRACE_MS);
      timer.unref?.();
      signal?.addEventListener("abort", onAbort, { once: true });
      this.pending.set(requestId, {
        resolve: (v) => { done(); resolve(v); },
        reject: (e) => { done(); reject(e); },
      });
      try {
        this.port.postMessage({ type, key, ...body });
      } catch (e) {
        done();
        reject(new RequestRejectedError("no-broker", "Request rejected: request broker unavailable"));
      }
    });
  }

  /** Sign one attempt (`req`: fields of a `RasterRequest`). */
  async prepare(route, req, opts = {}) {
    if (this.closed) throw new RequestContextClosedError();
    checkTarget(req.url);
    if (route.hooked) {
      return this.rpc("prepare", { routeId: route.id, request: requestFields(req) }, { ...opts, attempt: req.attempt ?? 0 });
    }
    const st = this.state.get(route.id);
    return { url: req.url, headers: st?.headers ?? null, credentials: route.credentials, expiresAtMs: st?.expiresAtMs ?? null,
      gen: this.genOf(route, req.url), routeId: route.id };
  }

  /** `held` when it is an earlier preparation of `req` at the current credential generation, else a new one. */
  renew(route, req, held, opts) {
    return held && !this.closed && this.genOf(route, req.url) === held.gen ? Promise.resolve(held) : this.prepare(route, req, opts);
  }

  /** The shared refresh of `route` for an attempt signed at `gen`. */
  refresh(route, req, status, gen, evidence, opts = {}) {
    if (this.closed) return Promise.resolve("deny");
    // Prepared locally from static state: a newer generation already arrived, just re-sign.
    if (!route.hooked && this.genOf(route, req.url) !== gen) return Promise.resolve("retry");
    // Eligibility is per response and decided before joining: only a 401 or an evidenced 403 on a
    // refreshable route may start or join the shared provider refresh. An ineligible response
    // shares a separate, provider-free check (the broker re-signs it if the generation advanced
    // and denies it otherwise), so it can never turn a concurrent eligible refresh into a denial.
    const eligible = Boolean(evidence) && route.refreshable === true;
    const okey = route.refreshScope === "object" ? objectKey(req.url) : "";
    const key = `${route.id}\n${gen}\n${okey}\n${eligible ? "refresh" : "check"}`;
    let pending = this.refreshes.get(key);
    if (!pending) {
      // Shared by every waiter: no waiter's cancellation cancels it.
      pending = this.rpc("refresh", { routeId: route.id, request: requestFields(req), status, gen, evidence: eligible },
        { fetchId: opts.fetchId ?? 0, attempt: req.attempt ?? 0 })
        .catch(() => "deny")
        .finally(() => this.refreshes.delete(key));
      this.refreshes.set(key, pending);
    }
    const signal = opts.signal;
    if (!signal) return pending;
    return new Promise((resolve, reject) => {
      if (signal.aborted) { reject(abortError(signal)); return; }
      const onAbort = () => reject(abortError(signal));
      signal.addEventListener("abort", onAbort, { once: true });
      pending.then((v) => { signal.removeEventListener("abort", onAbort); resolve(v); });
    });
  }

  /**
   * `authorizedFetch` for a planner-side read on `route` (protected or a public route with an
   * `http` policy). `http` overrides the route's policy (null: never retry); `budget` is the
   * logical read's shared attempt budget.
   */
  fetch(route, request, { fetch, engineHeaders, init, signal, fetchId = 0, http = route.http, budget, onDiscard, attemptTimeout, ahead, onPrepared }) {
    const secure = route.access === "protected";
    return authorizedFetch({
      request, engineHeaders, init, signal, fetch, secure, http, budget, onDiscard, attemptTimeout, ahead, onPrepared,
      cooldowns: this.cooldowns,
      ...(secure ? {
        prepare: (r, held) => this.renew(route, r, held, { signal, fetchId }),
        refresh: (r, status, prepared, evidence) => this.refresh(route, r, status, prepared.gen, evidence, { signal, fetchId }),
      } : {}),
    });
  }

  /**
   * Answer a decode worker's `auth` message (posted on its lane port). Runs outside the lane's
   * serialized message queue. `reply(m)` posts back on the same port.
   */
  serveDecoder(m, reply, lane) {
    lane.authPending ??= new Map();
    if (m.op === "cooldown") {
      // A decoder was throttled: pause this origin for the planner and every other lane.
      if (typeof m.origin === "string" && Number.isFinite(m.until)) this.cooldowns.note(m.origin, m.until, m.status);
      return;
    }
    if (m.op === "cancel") {
      lane.authPending.get(m.id)?.abort();
      lane.authPending.delete(m.id);
      return;
    }
    const ctrl = new AbortController();
    lane.authPending.set(m.id, ctrl);
    const send = (body) => {
      if (lane.authPending.get(m.id) !== ctrl) return;
      lane.authPending.delete(m.id);
      reply({ type: "authReply", id: m.id, ...body });
    };
    const fail = (e) => send({ ok: false, error: { name: e?.name, code: e?.code, status: e?.status, message: e?.message } });
    const req = m.request && typeof m.request.url === "string" ? requestFields(m.request) : null;
    const route = req ? this.route(req.url, req.kind) : null;
    if (!route || route.id !== m.routeId) {
      fail(new RequestRejectedError("unrouted", "Request rejected: route mismatch"));
      return;
    }
    const opts = { signal: ctrl.signal, fetchId: m.fetchId ?? 0 };
    if (m.op === "prepare") {
      // `held`: the generation of a preparation the decoder made earlier, confirmed while it is current.
      const held = typeof m.held === "string" ? { gen: m.held } : null;
      this.renew(route, req, held, opts).then((prepared) => send(prepared === held ? { ok: true, current: true } : { ok: true, prepared }), fail);
    } else if (m.op === "refresh") {
      this.refresh(route, req, m.status === 401 ? 401 : 403, String(m.gen), Boolean(m.evidence), opts)
        .then((verdict) => send({ ok: true, verdict }), fail);
    } else {
      fail(new RequestRejectedError("invalid", "Request rejected: unknown operation"));
    }
  }

  /** Drop every pending call (worker retired or scope closed). */
  close() {
    if (this.closed) return;
    this.closed = true;
    for (const entry of this.pending.values()) entry.reject(new RequestContextClosedError());
    this.pending.clear();
    try { this.port?.close(); } catch {}
  }
}

/**
 * Decode-worker client: prepare and refresh go to the planner over the lane port. `post(m)`
 * sends on the port; feed `authReply` messages to `receive`.
 */
export function decoderRequests(post) {
  let nextId = 1;
  const pending = new Map();
  let closed = false;
  // Origin cooldowns this decoder shares with the planner (and through it, every other lane).
  const cooldowns = new OriginCooldowns();
  cooldowns.onNote = (origin, until, status) => post({ type: "auth", op: "cooldown", origin, until, status });
  function call(body, signal) {
    if (closed) return Promise.reject(new RequestContextClosedError());
    if (signal?.aborted) return Promise.reject(abortError(signal));
    const id = nextId++;
    return new Promise((resolve, reject) => {
      const onAbort = () => {
        pending.delete(id);
        try { post({ type: "auth", op: "cancel", id }); } catch {}
        reject(abortError(signal));
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      pending.set(id, (m) => {
        signal?.removeEventListener("abort", onAbort);
        if (m.ok) resolve(m.current ? null : m.prepared ?? m.verdict);
        else reject(rpcError(m.error));
      });
      post({ type: "auth", id, ...body });
    });
  }
  const prepare = (auth, request, { signal, fetchId, held }) =>
    call({ op: "prepare", routeId: auth.routeId, fetchId, request: requestFields(request), held: held?.gen }, signal);
  return {
    cooldowns,
    /** Sign the first attempt of `request` ahead of `fetch` (its `ahead` option). */
    prepare,
    /** Apply a planner `cooldown` broadcast. */
    cooldown(m) {
      if (typeof m.origin === "string" && Number.isFinite(m.until)) cooldowns.note(m.origin, m.until, m.status, true);
    },
    receive(m) {
      const settle = pending.get(m.id);
      if (!settle) return;
      pending.delete(m.id);
      settle(m);
    },
    /** `authorizedFetch` for a decoder read; `auth` is the planner's `{ routeId }` for it. */
    fetch(auth, request, { fetch, engineHeaders, init, signal, fetchId, http = null, budget, onDiscard, attemptTimeout, ahead, onPrepared }) {
      return authorizedFetch({
        request, engineHeaders, init, signal, fetch, http, budget, onDiscard, attemptTimeout, ahead, onPrepared, cooldowns,
        // Only the planner knows the current credential generation: it confirms `held` or signs again.
        prepare: async (r, held) => await prepare(auth, r, { signal, fetchId, held }) ?? held,
        refresh: (r, status, prepared, evidence) => call({ op: "refresh", routeId: auth.routeId, fetchId,
          request: requestFields(r), status, gen: prepared.gen, evidence }, signal),
      });
    },
    /** A configured public route: no signing round trip, same policy, budget and cooldowns. */
    direct(request, { fetch, engineHeaders, init, signal, http = null, budget, onDiscard, attemptTimeout }) {
      return authorizedFetch({ request, engineHeaders, init, signal, fetch, secure: false, http, budget, onDiscard, attemptTimeout, cooldowns });
    },
    close() {
      closed = true;
      for (const settle of pending.values()) settle({ ok: false, error: { name: "RequestContextClosedError", message: "RequestContext is closed" } });
      pending.clear();
    },
  };
}
