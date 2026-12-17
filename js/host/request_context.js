// Access scopes for private data (`RequestContext`).
//
// One context is one immutable access scope: an account, grant and representation. Every
// client, MapLibre layer, worker tree and STAC/GeoParquet/header-pack cache bound to it shares
// its opaque `scopeId`; nothing keyed by that id is ever readable from another scope. A
// credential may rotate in place for the same grant (the logical source identity ignores
// signatures); login, logout or a permission change closes the context and constructs fresh
// instances under a new one.
//
// Routes classify request URLs:
//   { id, match, access?: "public" | "protected" = "protected", cachePartition? }
// `match` is a URL prefix string, a RegExp, or an array of either (structured-clonable, so the
// worker tree classifies with the same rules). The first matching route wins. An unrouted URL
// is public unless it carries credentials (userinfo or a signature query parameter), which
// makes it protected under the reserved route id "signed".
//
// Protected requests never read or write the persistent L2 byte cache and bypass the browser
// HTTP cache. A protected route may opt in with `cachePartition`: an app-issued opaque,
// non-secret id (never a token). Partitioned entries are keyed by a versioned SHA-256 over
// ["rg-l2-v2", "scoped", partition, routeId, logicalUrl, revision] and are readable only after a
// live network read in the current scope pinned a strong ETag and the object's length.
//
// `close()` is decisive: new work is rejected, `signal` aborts, every bound resource tears down
// (workers retired, GPU bands released, catalog/pack/footer caches cleared, MapLibre re-adds
// suppressed) and `generation` advances so late replies and cache writes are fenced.

import { hasCredentials, logicalUrl } from "./redact.js";

const ID = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const ACCESS = ["public", "protected"];

export class RequestContextClosedError extends Error {
  constructor(message = "RequestContext is closed") {
    super(message);
    this.name = "RequestContextClosedError";
  }
}

function normalizeMatch(match, id) {
  const list = Array.isArray(match) ? match : [match];
  if (!list.length) throw new TypeError(`Route "${id}" needs a \`match\``);
  return list.map((m) => {
    if (m instanceof RegExp) return new RegExp(m.source, m.flags.replace(/[gy]/g, ""));
    if (typeof m === "string" && m) {
      let u;
      try { u = new URL(m); } catch { throw new TypeError(`Route "${id}" match must be an absolute URL prefix or a RegExp`); }
      if (u.username || u.password || u.search || u.hash) {
        throw new TypeError(`Route "${id}" match must not carry credentials, a query or a fragment`);
      }
      return u.href;
    }
    throw new TypeError(`Route "${id}" match must be an absolute URL prefix or a RegExp`);
  });
}

/** Validate routes into their structured-clonable wire form. */
export function normalizeRoutes(routes = []) {
  if (!Array.isArray(routes)) throw new TypeError("`routes` must be an array");
  const seen = new Set();
  return routes.map((route, i) => {
    if (!route || typeof route !== "object") throw new TypeError(`Route ${i} must be an object`);
    const { id, match, access = "protected", cachePartition } = route;
    if (typeof id !== "string" || !ID.test(id) || id === "signed" || id === "public") {
      throw new TypeError(`Route ${i} needs an opaque \`id\` (1-128 of [A-Za-z0-9._:-]; "signed" and "public" are reserved)`);
    }
    if (seen.has(id)) throw new TypeError(`Duplicate route id "${id}"`);
    seen.add(id);
    if (!ACCESS.includes(access)) throw new TypeError(`Route "${id}" access must be "public" or "protected"`);
    if (cachePartition !== undefined && cachePartition !== null) {
      if (access !== "protected") throw new TypeError(`Route "${id}": cachePartition applies to protected routes only`);
      if (typeof cachePartition !== "string" || !ID.test(cachePartition)) {
        throw new TypeError(`Route "${id}": cachePartition must be an opaque, non-secret id (1-128 of [A-Za-z0-9._:-])`);
      }
    }
    return Object.freeze({
      id, access, match: Object.freeze(normalizeMatch(match, id)),
      cachePartition: access === "protected" ? cachePartition ?? null : null,
    });
  });
}

function matches(route, href) {
  return route.match.some((m) => (typeof m === "string" ? href.startsWith(m) : m.test(href)));
}

/**
 * Classify `url` under `routes` (normalized). Returns
 * `{ routeId, access, partition, logicalUrl, managed }`: `managed` is true when a protected
 * route owns the URL, so its signature is a managed wire credential outside the source identity.
 */
export function classifyUrl(routes, url, base) {
  let href;
  try {
    const u = base === undefined ? new URL(String(url), globalThis.location?.href) : new URL(String(url), base);
    u.hash = "";
    href = u.href;
  } catch {
    return { routeId: "signed", access: "protected", partition: null, logicalUrl: null, managed: false };
  }
  const credentials = hasCredentials(href);
  const route = (routes ?? []).find((r) => matches(r, href));
  if (route) {
    // A public route never vouches for credentials embedded in the URL itself.
    const access = credentials ? "protected" : route.access;
    const managed = access === "protected" && route.access === "protected";
    return { routeId: route.id, access, partition: managed ? route.cachePartition : null,
      logicalUrl: logicalUrl(href), managed };
  }
  return credentials
    ? { routeId: "signed", access: "protected", partition: null, logicalUrl: logicalUrl(href), managed: false }
    : { routeId: "public", access: "public", partition: null, logicalUrl: logicalUrl(href), managed: false };
}

function opaqueId() {
  const c = globalThis.crypto;
  if (c?.randomUUID) return "rgs-" + c.randomUUID();
  const bytes = new Uint8Array(16);
  c.getRandomValues(bytes);
  return "rgs-" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * Create an access scope. See the module header for routes and lifecycle.
 * @param {{ routes?: Array<{ id: string, match: string | RegExp | Array<string | RegExp>,
 *   access?: "public" | "protected", cachePartition?: string }> }} [options]
 */
export function createRequestContext(options = {}) {
  const routes = Object.freeze(normalizeRoutes(options.routes ?? []));
  const scopeId = opaqueId();
  const controller = new AbortController();
  const closers = new Set();
  let generation = 1;
  let closed = false;
  let closing = null;

  const context = {
    get scopeId() { return scopeId; },
    /** Advances on `close()`: work stamped with an older generation is fenced. */
    get generation() { return generation; },
    get closed() { return closed; },
    /** Aborted (with a `RequestContextClosedError`) when the context closes. */
    get signal() { return controller.signal; },
    get routes() { return routes; },
    /** Classify a URL: `{ scopeId, generation, routeId, access, partition, logicalUrl, managed }`. */
    resolve(url, base) {
      context.assertOpen();
      return { scopeId, generation, ...classifyUrl(routes, url, base) };
    },
    /** True when `url` must not appear in diagnostics, telemetry or share links. */
    isProtected(url, base) {
      return classifyUrl(routes, url, base).access === "protected";
    },
    assertOpen() {
      if (closed) throw new RequestContextClosedError();
    },
    /** True while open and `gen` is the current generation. */
    isCurrent(gen) {
      return !closed && gen === generation;
    },
    /**
     * Settle with `promise` only while the context stays open: a close before it settles
     * rejects with `RequestContextClosedError` and its eventual value is dropped.
     */
    guard(promise) {
      if (closed) return Promise.reject(new RequestContextClosedError());
      const gen = generation;
      return new Promise((resolve, reject) => {
        const off = context.onClose(() => reject(new RequestContextClosedError()));
        Promise.resolve(promise).then(
          (value) => { off(); if (context.isCurrent(gen)) resolve(value); else reject(new RequestContextClosedError()); },
          (error) => { off(); reject(context.isCurrent(gen) ? error : new RequestContextClosedError()); },
        );
      });
    },
    /** Register teardown for a bound resource; returns an unsubscribe. Runs at once if closed. */
    onClose(fn) {
      if (typeof fn !== "function") throw new TypeError("onClose(fn) needs a function");
      if (closed) {
        queueMicrotask(() => { try { fn(); } catch {} });
        return () => {};
      }
      closers.add(fn);
      return () => closers.delete(fn);
    },
    /** The structured-clonable form posted to workers (routes carry no functions or secrets). */
    wire() {
      return { scopeId, generation, routes: routes.map((r) => ({ ...r, match: [...r.match] })) };
    },
    /**
     * Close the scope. Idempotent; resolves once every bound resource's teardown settled.
     * Keep `RastergeistClient.clearDiskCache()` for an explicit global purge.
     */
    close() {
      if (closing) return closing;
      closed = true;
      generation++;
      // Publish the shared promise before running any user code so reentrant close() calls
      // (e.g. from an abort listener or teardown) return it instead of re-entering teardown.
      let finish;
      closing = new Promise((resolve) => { finish = resolve; });
      const results = [];
      try {
        controller.abort(new RequestContextClosedError());
      } catch (error) { results.push(Promise.reject(error)); }
      for (const fn of [...closers]) {
        try { results.push(fn()); } catch (error) { results.push(Promise.reject(error)); }
      }
      closers.clear();
      Promise.allSettled(results).then(() => finish());
      return closing;
    },
    toJSON() { return { scopeId, closed }; },
  };
  return Object.freeze(context);
}

/** True for objects created by `createRequestContext`. */
export function isRequestContext(value) {
  return Boolean(value && typeof value === "object" && typeof value.scopeId === "string" &&
    typeof value.onClose === "function" && typeof value.wire === "function");
}
