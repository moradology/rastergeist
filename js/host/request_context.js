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
//   { id, match?, origin?, pathPrefix?, kinds?, access?: "public" | "protected" = "protected",
//     cachePartition?, credentials?, headers?, transformRequest?, refreshScope?, refresh?,
//     prefetch? }
// `match` is a URL prefix string, a RegExp, or an array of either; `origin` (+ a normalized,
// segment-wise `pathPrefix`) is the strict form. `kinds` limits a route to some request kinds
// ("raster" | "child" | "stac-search" | "parquet-manifest" | "parquet-range" | "header-pack").
// Every given criterion must hold; the first matching route wins. An unrouted URL is public
// unless it carries credentials (userinfo or a signature query parameter), which makes it
// protected under the reserved route id "signed".
//
// Protected requests never read or write the persistent L2 byte cache and bypass the browser
// HTTP cache. A protected route may opt in with `cachePartition`: an app-issued opaque,
// non-secret id (never a token). Partitioned entries are keyed by a versioned SHA-256 over
// ["rg-l2-v3", "scoped", partition, routeId, object URL, revision], where the object URL is that of
// the object actually read (a Zarr chunk, not its store) as sent, minus its credentials and rotating
// signature metadata, and are readable only after a live network read of the object in the
// current scope pinned a strong ETag and its length. A read neither uses nor fills L2 when a store
// and a child object are on routes that disagree on the partition, or when a header or
// `transformRequest` patch does more than authorize. A route with `transformRequest` is therefore
// signed before its L2 lookup.
//
// Request hooks (protected routes only). A protected route attaches `headers` (static, rotated
// with `updateHeaders`), `credentials` (default "omit") and the patch of `transformRequest` (an
// exact-operation signer: method, range and suffix resume are each signed on their own) to
// requests it owns, and nothing to any other destination. Protected requests are HTTPS (or
// loopback HTTP), carry no userinfo, never follow redirects, and a patch may change only the
// query (never origin, path, version selectors or engine-owned headers such as Range). A readable
// 401/403 is intercepted before any byte reaches a parser: one refresh per (route, credential
// generation[, object]) is shared by every waiter, a 403 needs positive expiry evidence, the
// provider must answer "retry", and each request replays at most once (never anonymously).
// Callbacks run on this (the caller's) thread: worker trees reach them through a MessagePort
// broker (`openBroker`), and requests on routes without `transformRequest` need no round trip.
//
// HTTP policy (`http`, every route). Configured routes retry a transient 429/503 on a foreground
// GET/HEAD at most `maxTransientRetries` (default 2) times, honoring a visible `Retry-After`
// (seconds or HTTP-date) or else capped exponential backoff with full jitter, within `maxWaitMs`
// (default 8000) of total waiting: a longer `Retry-After` fails the read with `retryAfterMs`
// instead of being shortened. Every 429/503 (retried or not) also opens a cooldown shared by every
// read of that (scope, origin): caller-thread reads, every attached planner and its decoders. One logical read spends at most 4 physical attempts across auth refresh,
// throttle retries and suffix resume. `rangeMode: "strict"` (the default of protected routes)
// requires a `Content-Range` on every 206; unconfigured reads stay single-attempt and
// "compatible". `crossOriginIfMatch` opts into sending a strong `If-Match` cross-origin where the
// server's CORS preflight allows it.
//
// `close()` is decisive: new work is rejected, `signal` aborts, every bound resource tears down
// (workers retired, GPU bands released, catalog/pack/footer caches cleared, MapLibre re-adds
// suppressed) and `generation` advances so late replies and cache writes are fenced.

import { MAX_ATTEMPTS, OriginCooldowns, backoffMs, parseRetryAfter, sleepAbortable } from "./fetch_timing.mjs";
import { RequestHttpError, hasCredentials, identityKey, logicalUrl, withNetwork } from "./redact.js";

const ID = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$/;
const ACCESS = ["public", "protected"];
export const REQUEST_KINDS = Object.freeze(["raster", "child", "stac-search", "parquet-manifest", "parquet-range", "header-pack"]);
const CREDENTIALS = ["omit", "same-origin", "include"];
const REFRESH_SCOPES = ["route", "object"];
/** Default deadline for one `transformRequest` or `refresh` call. */
export const PROVIDER_TIMEOUT_MS = 5000;
/** A 403 counts as expiry evidence when the attempt's credential expires within this window. */
export const EXPIRY_SKEW_MS = 30000;

// Headers the engine (or the browser) owns: a route or a patch may never set them.
const ENGINE_OWNED = new Set([
  "range", "if-match", "if-none-match", "if-modified-since", "if-unmodified-since", "if-range",
  "host", "content-length", "content-type", "content-encoding", "transfer-encoding", "te", "trailer",
  "connection", "keep-alive", "upgrade", "expect", "origin", "referer", "cookie", "cookie2", "set-cookie",
  "date", "dnt", "via", "accept-encoding", "accept-charset", "cache-control", "pragma",
  "access-control-request-headers", "access-control-request-method",
  "x-http-method", "x-http-method-override", "x-method-override",
]);
const TOKEN = /^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/;
const VALUE = /^[\t\x20-\x7e\x80-\xff]*$/;

export class RequestContextClosedError extends Error {
  constructor(message = "RequestContext is closed") {
    super(message);
    this.name = "RequestContextClosedError";
  }
}

/** A request a route's policy refused (userinfo, plain HTTP, a redirect, an invalid patch...). */
export class RequestRejectedError extends Error {
  constructor(code, message = `Request rejected: ${code}`) {
    super(message);
    this.name = "RequestRejectedError";
    this.code = code;
  }
}

/** A 401/403 the route could not (or may no longer) refresh. Never carries a URL or body. */
export class RequestAuthError extends Error {
  constructor(status, message = `HTTP ${status}: access denied`) {
    super(message);
    this.name = "RequestAuthError";
    this.status = status;
  }
}

const RANGE_MODES = ["compatible", "strict"];

/** Default HTTP policy of a configured route (`rangeMode` is strict for protected routes). */
export function normalizeHttp(http, id, secure = true) {
  if (http !== undefined && (http === null || typeof http !== "object" || Array.isArray(http))) {
    throw new TypeError(`Route "${id}" http must be an object`);
  }
  const { maxTransientRetries = 2, maxWaitMs = 8000, rangeMode = "compatible",
    crossOriginIfMatch = false } = http ?? {};
  if (maxTransientRetries !== 0 && maxTransientRetries !== 1 && maxTransientRetries !== 2) {
    throw new TypeError(`Route "${id}" http.maxTransientRetries must be 0, 1 or 2`);
  }
  if (typeof maxWaitMs !== "number" || !Number.isFinite(maxWaitMs) || maxWaitMs < 0) {
    throw new TypeError(`Route "${id}" http.maxWaitMs must be a non-negative finite number`);
  }
  if (!RANGE_MODES.includes(rangeMode)) throw new TypeError(`Route "${id}" http.rangeMode must be "compatible" or "strict"`);
  if (typeof crossOriginIfMatch !== "boolean") throw new TypeError(`Route "${id}" http.crossOriginIfMatch must be a boolean`);
  return Object.freeze({ maxTransientRetries, maxWaitMs, rangeMode, crossOriginIfMatch });
}

/** True for errors that must stop discovery outright (no fallback backend, no retry). */
export function isRequestDenial(error) {
  const name = error?.name;
  return name === "RequestAuthError" || name === "RequestRejectedError" || name === "RequestContextClosedError";
}

const isLoopbackHost = (host) => host === "localhost" || host === "127.0.0.1" || host === "[::1]" ||
  /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(host);

/** HTTPS, or plain HTTP to a loopback host (local development and tests). */
export function isSecureTarget(u) {
  return u.protocol === "https:" || (u.protocol === "http:" && isLoopbackHost(u.hostname));
}

/** Validate a header record: names are tokens, values carry no CR/LF/NUL, nothing engine-owned. */
export function normalizeHeaders(headers, fail = (msg) => new TypeError(msg)) {
  if (headers === undefined || headers === null) return null;
  if (typeof headers !== "object" || Array.isArray(headers)) throw fail("headers must be a plain record of strings");
  const out = {};
  const seen = new Set();
  for (const [name, value] of Object.entries(headers)) {
    const lower = name.toLowerCase();
    if (!TOKEN.test(name)) throw fail(`invalid header name "${name}"`);
    if (ENGINE_OWNED.has(lower) || lower.startsWith("proxy-") || lower.startsWith("sec-")) {
      throw fail(`header "${name}" is engine-owned and cannot be set`);
    }
    if (seen.has(lower)) throw fail(`duplicate header "${name}"`);
    if (typeof value !== "string" || !VALUE.test(value)) throw fail(`header "${name}" needs a single-line string value`);
    seen.add(lower);
    out[name] = value;
  }
  return Object.freeze(out);
}

function normalizeMatch(match, id, secure) {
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
      if (secure && !isSecureTarget(u)) throw new TypeError(`Route "${id}" is protected: its match must be HTTPS (or loopback HTTP)`);
      return u.href;
    }
    throw new TypeError(`Route "${id}" match must be an absolute URL prefix or a RegExp`);
  });
}

function normalizeOrigin(origin, id, secure) {
  let u;
  try { u = new URL(String(origin)); } catch { throw new TypeError(`Route "${id}" origin must be an absolute http(s) origin`); }
  if ((u.protocol !== "https:" && u.protocol !== "http:") || u.username || u.password || u.search || u.hash ||
      u.pathname !== "/" || !/^[a-z][a-z0-9+.-]*:\/\/[^/?#]+\/?$/i.test(String(origin))) {
    throw new TypeError(`Route "${id}" origin must be a bare http(s) origin (scheme, host and port only)`);
  }
  if (secure && !isSecureTarget(u)) throw new TypeError(`Route "${id}" is protected: its origin must be HTTPS (or loopback HTTP)`);
  return u.origin;
}

function normalizePathPrefix(prefix, id) {
  if (prefix === undefined || prefix === null) return "/";
  if (typeof prefix !== "string" || !prefix.startsWith("/") || /[?#\\]|%2f|%5c/i.test(prefix)) {
    throw new TypeError(`Route "${id}" pathPrefix must be an absolute path without query, fragment or encoded separators`);
  }
  const path = new URL(prefix, "https://route.invalid").pathname;
  if (path !== prefix && path !== prefix.replace(/\/+$/, "/")) {
    throw new TypeError(`Route "${id}" pathPrefix must be normalized (no "." or ".." segments)`);
  }
  return path.length > 1 ? path.replace(/\/+$/, "") || "/" : "/";
}

/** Validate routes into their structured-clonable wire form (no functions, no secrets). */
export function normalizeRoutes(routes = []) {
  return normalizeRouteSpecs(routes).map((r) => r.wire);
}

/** Validate routes; returns `[{ wire, headers, transformRequest, refresh }]`. */
function normalizeRouteSpecs(routes = []) {
  if (!Array.isArray(routes)) throw new TypeError("`routes` must be an array");
  const seen = new Set();
  return routes.map((route, i) => {
    if (!route || typeof route !== "object") throw new TypeError(`Route ${i} must be an object`);
    const { id, match, origin, pathPrefix, kinds, access = "protected", cachePartition, credentials,
      headers, transformRequest, refresh, refreshScope = "route", prefetch, http } = route;
    if (typeof id !== "string" || !ID.test(id) || id === "signed" || id === "public") {
      throw new TypeError(`Route ${i} needs an opaque \`id\` (1-128 of [A-Za-z0-9._:-]; "signed" and "public" are reserved)`);
    }
    if (seen.has(id)) throw new TypeError(`Duplicate route id "${id}"`);
    seen.add(id);
    if (!ACCESS.includes(access)) throw new TypeError(`Route "${id}" access must be "public" or "protected"`);
    const secure = access === "protected";
    if (match === undefined && origin === undefined) throw new TypeError(`Route "${id}" needs a \`match\` or an \`origin\``);
    if (pathPrefix !== undefined && origin === undefined) throw new TypeError(`Route "${id}": pathPrefix needs an \`origin\``);
    if (cachePartition !== undefined && cachePartition !== null) {
      if (!secure) throw new TypeError(`Route "${id}": cachePartition applies to protected routes only`);
      if (typeof cachePartition !== "string" || !ID.test(cachePartition)) {
        throw new TypeError(`Route "${id}": cachePartition must be an opaque, non-secret id (1-128 of [A-Za-z0-9._:-])`);
      }
    }
    let kindList = null;
    if (kinds !== undefined && kinds !== null) {
      if (!Array.isArray(kinds) || !kinds.length || kinds.some((k) => !REQUEST_KINDS.includes(k))) {
        throw new TypeError(`Route "${id}" kinds must be a non-empty subset of ${REQUEST_KINDS.join(", ")}`);
      }
      kindList = Object.freeze([...new Set(kinds)]);
    }
    if (credentials !== undefined && !CREDENTIALS.includes(credentials)) {
      throw new TypeError(`Route "${id}" credentials must be "omit", "same-origin" or "include"`);
    }
    if (transformRequest !== undefined && typeof transformRequest !== "function") throw new TypeError(`Route "${id}" transformRequest must be a function`);
    if (refresh !== undefined && typeof refresh !== "function") throw new TypeError(`Route "${id}" refresh must be a function`);
    if (!REFRESH_SCOPES.includes(refreshScope)) throw new TypeError(`Route "${id}" refreshScope must be "route" or "object"`);
    if (prefetch !== undefined && typeof prefetch !== "boolean") throw new TypeError(`Route "${id}" prefetch must be a boolean`);
    const routeHeaders = normalizeHeaders(headers, (msg) => new TypeError(`Route "${id}": ${msg}`));
    if (!secure && (routeHeaders || transformRequest || refresh || (credentials && credentials !== "omit"))) {
      throw new TypeError(`Route "${id}" is public: it cannot attach headers, cookies, signatures or refresh hooks`);
    }
    const wire = Object.freeze({
      id, access,
      match: match === undefined ? null : Object.freeze(normalizeMatch(match, id, secure)),
      origin: origin === undefined ? null : normalizeOrigin(origin, id, secure),
      pathPrefix: origin === undefined ? null : normalizePathPrefix(pathPrefix, id),
      kinds: kindList,
      cachePartition: secure ? cachePartition ?? null : null,
      credentials: credentials ?? "omit",
      hooked: Boolean(transformRequest),
      refreshable: Boolean(refresh),
      refreshScope,
      // Speculative prefetch would spend a grant (or a requester-pays bill) on guesses.
      prefetch: prefetch ?? !secure,
      http: normalizeHttp(http, id, secure),
    });
    return { wire, headers: routeHeaders, transformRequest, refresh };
  });
}

function pathWithin(path, prefix) {
  if (prefix === "/") return true;
  // Encoded separators could smuggle a path past a segment check: such a URL is unrouted.
  if (/%2f|%5c/i.test(path)) return false;
  return path === prefix || path.startsWith(prefix + "/");
}

function routeMatches(route, u, href, kind) {
  if (kind && route.kinds && !route.kinds.includes(kind)) return false;
  if (route.origin && (u.origin !== route.origin || !pathWithin(u.pathname, route.pathPrefix ?? "/"))) return false;
  if (route.match && !route.match.some((m) => (typeof m === "string" ? href.startsWith(m) : m.test(href)))) return false;
  return true;
}

function parseHref(url, base) {
  const u = base === undefined ? new URL(String(url), globalThis.location?.href) : new URL(String(url), base);
  u.hash = "";
  return u;
}

/** The first route (wire form) owning `url` for a request of `kind` (any kind when omitted), or null. */
export function findRoute(routes, url, kind, base) {
  let u;
  try { u = parseHref(url, base); } catch { return null; }
  return (routes ?? []).find((r) => routeMatches(r, u, u.href, kind)) ?? null;
}

/**
 * Classify `url` under `routes` (normalized). Returns
 * `{ routeId, access, partition, logicalUrl, managed }`: `managed` is true when a protected
 * route owns the URL, so its signature is a managed wire credential outside the source identity.
 */
export function classifyUrl(routes, url, base, kind) {
  let u;
  try {
    u = parseHref(url, base);
  } catch {
    return { routeId: "signed", access: "protected", partition: null, logicalUrl: null, managed: false };
  }
  const href = u.href;
  const credentials = hasCredentials(href);
  const route = (routes ?? []).find((r) => routeMatches(r, u, href, kind));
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

/** The key an object-scoped grant refreshes under: origin + path + version selectors. */
export function objectKey(url) {
  try { return logicalUrl(url) ?? String(url); } catch { return String(url); }
}

/** Reject a target a protected route may never send credentials to. */
export function checkTarget(url) {
  let u;
  try { u = new URL(String(url)); } catch { throw new RequestRejectedError("invalid-url", "Request rejected: invalid URL"); }
  if (u.username || u.password) throw new RequestRejectedError("userinfo", "Request rejected: URL carries userinfo");
  if (!isSecureTarget(u)) throw new RequestRejectedError("insecure", "Request rejected: protected requests require HTTPS");
  return u;
}

/**
 * Validate a `transformRequest` patch for `request`. v1 lets a signer change only the query
 * (never origin, path or version selectors), add non-engine headers and report an expiry.
 */
export function validatePatch(patch, request) {
  if (patch === undefined || patch === null) return { url: null, headers: null, expiresAtMs: null };
  const fail = (msg) => new RequestRejectedError("invalid-patch", `Request rejected: ${msg}`);
  if (typeof patch !== "object" || Array.isArray(patch)) throw fail("transformRequest must return { url?, headers?, expiresAtMs? }");
  for (const key of Object.keys(patch)) {
    if (key !== "url" && key !== "headers" && key !== "expiresAtMs") throw fail(`a patch cannot set "${key}"`);
  }
  let url = null;
  if (patch.url !== undefined && patch.url !== null) {
    let to;
    try { to = new URL(String(patch.url)); } catch { throw fail("patched URL is invalid"); }
    const from = new URL(request.url);
    if (to.username || to.password) throw new RequestRejectedError("userinfo", "Request rejected: patched URL carries userinfo");
    if (to.hash) throw fail("patched URL carries a fragment");
    if (to.origin !== from.origin) throw new RequestRejectedError("cross-origin", "Request rejected: a signer cannot change the origin");
    if (to.pathname !== from.pathname) throw new RequestRejectedError("path-mutation", "Request rejected: a signer cannot change the path");
    if (identityKey(to.href) !== identityKey(from.origin + from.pathname + from.search)) {
      throw new RequestRejectedError("version-mutation", "Request rejected: a signer cannot change version selectors");
    }
    url = to.href;
  }
  const headers = normalizeHeaders(patch.headers, fail);
  const exp = patch.expiresAtMs;
  if (exp !== undefined && exp !== null && !(typeof exp === "number" && Number.isFinite(exp))) throw fail("expiresAtMs must be a finite number");
  return { url, headers, expiresAtMs: exp ?? null };
}

/** Plain-object copy of a `HeadersInit`. */
export function headerRecord(init) {
  if (!init) return {};
  if (typeof Headers === "function" && init instanceof Headers) return Object.fromEntries(init.entries());
  if (Array.isArray(init)) return Object.fromEntries(init);
  return { ...init };
}

function headerValue(record, name) {
  const lower = name.toLowerCase();
  for (const [k, v] of Object.entries(record)) if (k.toLowerCase() === lower) return v;
  return undefined;
}

/** The serializable fields of a `RasterRequest` (callbacks receive these plus a `signal`). */
export function requestFields(r) {
  const out = { kind: r.kind, url: r.url, method: r.method, mode: r.mode, attempt: r.attempt ?? 0, reason: r.reason ?? "initial" };
  if (r.parentUrl) out.parentUrl = r.parentUrl;
  if (r.range) out.range = r.range;
  if (r.ifMatch) out.ifMatch = r.ifMatch;
  if (typeof r.body === "string") out.body = r.body;
  return out;
}

/** `promise`, but rejecting as soon as `signal` aborts (the promise itself runs on for others). */
function abortable(promise, signal) {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(signal.reason);
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(signal.reason);
    signal.addEventListener("abort", onAbort, { once: true });
    Promise.resolve(promise).then(
      (v) => { signal.removeEventListener("abort", onAbort); resolve(v); },
      (e) => { signal.removeEventListener("abort", onAbort); reject(e); },
    );
  });
}

async function cancelBody(response) {
  try { await response.body?.cancel(); } catch {}
}

/**
 * The body of a `Request` input, consumed as `fetch` would: a UTF-8 string when it decodes as
 * one (so it can be signed and replayed), the raw bytes otherwise, `undefined` when it has none.
 */
async function requestBody(request) {
  if (request.body === null) return undefined;
  if (request.bodyUsed) throw new TypeError("Request body has already been used");
  const bytes = await request.arrayBuffer();
  try { return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes); } catch { return bytes; }
}

/**
 * Run one request on a configured route: prepare (sign) it, fetch it, and classify a readable
 * 401/403/429/503 before anything downstream sees headers or bytes. A protected route (`secure`)
 * never follows redirects and replays a 401/403 at most once, after its route's shared refresh
 * approved it. With an `http` policy, a 429/503 on a GET/HEAD is retried (see the module header);
 * every physical attempt, throttle retry, millisecond of waiting and the one refresh are charged to
 * `budget` (shared with suffix resumes), and `transformRequest` re-runs after each sleep. Failures reject with `RequestAuthError` / `RequestHttpError`.
 * `ahead` is a preparation of the first attempt the caller already started. Unless it expires within
 * `EXPIRY_SKEW_MS`, `prepare` gets it as `held` and returns it if its credential generation is still
 * current, else a new one. `onPrepared` sees every preparation before it is sent.
 *
 * @param {{ request: object, engineHeaders?: Record<string,string>, init?: RequestInit,
 *   prepare?: (r: object, held?: object|null) => Promise<{ url: string, headers: Record<string,string>|null,
 *     credentials: RequestCredentials, expiresAtMs: number|null, gen: string }>,
 *   refresh?: (r: object, status: 401|403, prepared: object, evidence: boolean) => Promise<"retry"|"deny">,
 *   fetch: (url: string, init: RequestInit) => Promise<Response>, signal?: AbortSignal,
 *   secure?: boolean, http?: object|null,
 *   budget?: { used: number, max: number, transient?: number, waited?: number, refreshed?: boolean },
 *   cooldowns?: OriginCooldowns|null, onDiscard?: (why: string) => void,
 *   attemptTimeout?: (p: Promise<Response>) => Promise<Response>,
 *   ahead?: Promise<object>|null, onPrepared?: ((prepared: object) => void)|null,
 *   sleep?: Function, now?: () => number, rng?: () => number }} o
 */
export async function authorizedFetch({
  request, engineHeaders = {}, init = {}, prepare, refresh, fetch, signal, secure = true, http = null,
  budget = null, cooldowns = null, onDiscard = null, attemptTimeout = null, ahead = null, onPrepared = null,
  sleep = sleepAbortable, now = Date.now, rng = Math.random,
}) {
  const method = request.method ?? "GET";
  // A POST replays only for read-only STAC searches; everything else here is GET/HEAD.
  const replayable = (method !== "POST" || request.kind === "stac-search") &&
    (init.body === undefined || init.body === null || typeof init.body === "string");
  // One logical read (initial request + suffix resume) shares attempts, throttle retries, waiting
  // and its single refresh: a resume never starts a fresh retry or wait allowance.
  const spent = budget ?? { used: 0, max: MAX_ATTEMPTS };
  spent.transient ??= 0;
  spent.waited ??= 0;
  spent.refreshed ??= false;
  const throttleable = Boolean(http) && http.maxTransientRetries > 0 && (method === "GET" || method === "HEAD");
  let origin = "";
  try { origin = new URL(request.url).origin; } catch {}
  let attempt = request.attempt ?? 0;
  let reason = request.reason ?? "initial";
  // Wall-clock time up to which this read's waiting is already charged (its own throttle sleep).
  let paidUntil = -Infinity;
  const failure = (status, retryAfterMs) => new RequestHttpError(status === 429 ? "rate-limited" : "unavailable",
    { status, retryAfterMs, attempt: spent.used });
  for (;;) {
    signal?.throwIfAborted();
    // Another read of this origin was told to back off: wait it out instead of piling on, and
    // recheck after every wake (a concurrent 429/503 may have extended it meanwhile).
    while (throttleable && cooldowns) {
      const cooling = cooldowns.remaining(origin);
      if (!(cooling.ms > 0)) break;
      const t = now();
      const until = t + cooling.ms;
      // Nothing past this read's own throttle sleep (timer skew): it already waited that out.
      if (until <= paidUntil) break;
      // Only the part past what this read already paid for is charged again.
      const charge = until - Math.max(t, paidUntil);
      if (spent.waited + charge > http.maxWaitMs) throw failure(cooling.status || 429, Math.ceil(cooling.ms));
      ahead = null; // A signature may expire while waiting.
      await sleep(cooling.ms, signal);
      spent.waited += charge;
      paidUntil = Math.max(paidUntil, until);
      signal?.throwIfAborted();
    }
    if (spent.used >= spent.max) {
      const resume = reason === "resume";
      throw new RequestHttpError(resume ? "truncated" : "http", { attempt: spent.used, phase: resume ? "resume" : "headers",
        message: "request attempt budget exhausted" });
    }
    const r = { ...request, method, attempt, reason };
    // Whatever the caller did since (a storage lookup) used up part of the signature's life.
    let held = ahead && await abortable(ahead, signal);
    if (held?.expiresAtMs != null && held.expiresAtMs - now() < EXPIRY_SKEW_MS) held = null;
    ahead = null;
    const prepared = secure
      ? await abortable(prepare(r, held), signal)
      : { url: request.url, headers: null, credentials: undefined, expiresAtMs: null };
    signal?.throwIfAborted();
    // A 429/503 elsewhere may have opened (or extended) this origin's cooldown while an async
    // signer ran: wait it out (re-signing afterwards) instead of sending this attempt now.
    if (throttleable && cooldowns && secure) {
      const cooling = cooldowns.remaining(origin);
      if (cooling.ms > 0 && now() + cooling.ms > paidUntil) continue;
    }
    if (secure) onPrepared?.(prepared);
    spent.used++;
    let pending = fetch(prepared.url, secure ? {
      ...init,
      method,
      headers: { ...engineHeaders, ...(prepared.headers ?? {}) },
      credentials: prepared.credentials ?? "omit",
      redirect: "error",
      cache: "no-store",
      ...(signal ? { signal } : {}),
    } : { ...init, method, headers: engineHeaders, ...(signal ? { signal } : {}) });
    if (attemptTimeout) pending = attemptTimeout(pending);
    const response = await pending;
    if (secure) {
      if (response.redirected || response.type === "opaqueredirect" || (response.status >= 300 && response.status < 400)) {
        await cancelBody(response);
        throw new RequestRejectedError("redirect", "Request rejected: protected requests never follow redirects");
      }
      if (response.url) {
        let landed = null;
        try { landed = new URL(response.url); } catch {}
        const sent = new URL(prepared.url);
        if (landed && (landed.origin !== sent.origin || landed.pathname !== sent.pathname)) {
          await cancelBody(response);
          throw new RequestRejectedError("redirect", "Request rejected: protected requests never follow redirects");
        }
      }
    }
    const status = response.status;
    if (status === 429 || status === 503) {
      // Classified before any header is parsed or cached: never a validator change.
      await cancelBody(response);
      const asked = parseRetryAfter(response.headers?.get?.("Retry-After") ?? null, now());
      const remaining = throttleable ? http.maxWaitMs - spent.waited : 0;
      // A server-requested delay is never shortened: wait it out or fail with it. Without one,
      // an exhausted wait budget fails instead of spinning zero-delay retries.
      const retry = throttleable && replayable && spent.transient < http.maxTransientRetries &&
        spent.used < spent.max && (asked != null ? asked <= remaining : remaining > 0);
      const delay = asked ?? backoffMs(spent.transient, rng, retry ? remaining : undefined);
      const until = now() + delay;
      // Every 429/503 tells this origin's other reads to back off, whether or not this one retries.
      cooldowns?.note(origin, until, status);
      if (!retry) throw failure(status, asked ?? undefined);
      onDiscard?.("throttle");
      await sleep(delay, signal);
      spent.waited += delay;
      paidUntil = Math.max(paidUntil, until);
      spent.transient++;
      attempt++;
      reason = "retry";
      continue;
    }
    if (status !== 401 && status !== 403) return response;
    // Nothing of a rejected response is read: it may echo the credential.
    await cancelBody(response);
    if (!secure) throw new RequestHttpError(status === 401 ? "unauthorized" : "forbidden", { status, attempt: spent.used });
    if (spent.refreshed || !replayable || spent.used >= spent.max) {
      throw Object.assign(new RequestAuthError(status), { attempt: spent.used });
    }
    const evidence = status === 401 ||
      (prepared.expiresAtMs != null && prepared.expiresAtMs <= Date.now() + EXPIRY_SKEW_MS);
    // Waiters share one refresh; a cancelled waiter leaves it at once, the others keep waiting.
    onDiscard?.("refresh");
    const verdict = await abortable(refresh(r, status, prepared, evidence), signal);
    signal?.throwIfAborted();
    if (verdict !== "retry") throw Object.assign(new RequestAuthError(status), { attempt: spent.used });
    spent.refreshed = true;
    attempt++;
    reason = "refresh";
  }
}

/**
 * Settle with `promise`, or reject once `ms` elapse (aborting `ctrl`) or `signal` aborts.
 */
export function providerDeadline(promise, ms, ctrl, signal) {
  return new Promise((resolve, reject) => {
    let timer = null;
    const onAbort = () => finish(() => reject(signal.reason ?? new RequestRejectedError("aborted", "Request aborted")));
    const finish = (fn) => {
      clearTimeout(timer);
      signal?.removeEventListener?.("abort", onAbort);
      fn();
    };
    if (ms > 0 && Number.isFinite(ms)) {
      timer = setTimeout(() => {
        const error = new RequestRejectedError("provider-timeout", `Request rejected: credential provider timed out after ${ms} ms`);
        ctrl?.abort(error);
        finish(() => reject(error));
      }, ms);
      timer.unref?.();
    }
    if (signal?.aborted) { onAbort(); return; }
    signal?.addEventListener?.("abort", onAbort, { once: true });
    Promise.resolve(promise).then((v) => finish(() => resolve(v)), (e) => finish(() => reject(e)));
  });
}

function opaqueId() {
  const c = globalThis.crypto;
  if (c?.randomUUID) return "rgs-" + c.randomUUID();
  const bytes = new Uint8Array(16);
  c.getRandomValues(bytes);
  return "rgs-" + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

const OWN_ERRORS = ["RequestAuthError", "RequestRejectedError", "RequestContextClosedError"];
const RPC_ERROR_FIELDS = (e) => OWN_ERRORS.includes(e?.name)
  ? { name: e.name, code: e.code, status: e.status, message: e.message }
  // A provider's own message can carry anything: only our fixed phrases cross the wire.
  : { name: "RequestRejectedError", code: "provider-error", message: "Request rejected: credential provider failed" };

/** Rebuild an error posted by `RPC_ERROR_FIELDS`. */
export function rpcError(fields) {
  if (fields?.name === "RequestAuthError") return new RequestAuthError(fields.status ?? 403, fields.message);
  if (fields?.name === "RequestContextClosedError") return new RequestContextClosedError(fields.message);
  return new RequestRejectedError(fields?.code ?? "provider-error", fields?.message ?? "Request rejected");
}

/**
 * Create an access scope. See the module header for routes and lifecycle.
 * @param {{ routes?: object[], providerTimeoutMs?: number }} [options]
 */
export function createRequestContext(options = {}) {
  const specs = normalizeRouteSpecs(options.routes ?? []);
  const routes = Object.freeze(specs.map((s) => s.wire));
  const providerTimeoutMs = options.providerTimeoutMs ?? PROVIDER_TIMEOUT_MS;
  if (!(providerTimeoutMs > 0) || !Number.isFinite(providerTimeoutMs)) throw new TypeError("providerTimeoutMs must be a positive finite number");
  const scopeId = opaqueId();
  const controller = new AbortController();
  const closers = new Set();
  // Mutable per-route credential state: rotated headers and the credential generation.
  const state = new Map(specs.map((s) => [s.wire.id, {
    spec: s, headers: s.headers, expiresAtMs: null, gen: 1, objectGens: new Map(),
  }]));
  const refreshes = new Map();
  const brokers = new Set();
  // Shared by every caller-thread read (STAC search, GeoParquet, header packs) of this scope and,
  // through the brokers, by every planner (and its decoder lanes) attached to it.
  const cooldowns = new OriginCooldowns();
  let generation = 1;
  let closed = false;
  let closing = null;
  let requestSerial = 0;

  const genOf = (st, url) => st.spec.wire.refreshScope === "object"
    ? `${st.gen}.${st.objectGens.get(objectKey(url)) ?? 0}` : `${st.gen}`;
  const broadcast = (msg, except = null) => { for (const b of brokers) if (b !== except) b.post(msg); };
  const cooldownMsg = (origin, until, status) => ({ type: "cooldown", origin, until, status });
  cooldowns.onNote = (origin, until, status) => broadcast(cooldownMsg(origin, until, status));
  const routeState = (st) => ({ type: "routeState", routeId: st.spec.wire.id, headers: st.headers, gen: st.gen,
    expiresAtMs: st.expiresAtMs });

  /** Sign one attempt of `req` (fields of a `RasterRequest`) on `route` (wire form). */
  async function prepareOn(route, req, signal) {
    context.assertOpen();
    const st = state.get(route.id);
    if (!st || route.access !== "protected") throw new RequestRejectedError("unrouted", "Request rejected: no protected route");
    checkTarget(req.url);
    const gen = genOf(st, req.url);
    let patch = { url: null, headers: null, expiresAtMs: null };
    if (st.spec.transformRequest) {
      const ctrl = new AbortController();
      const joined = signal ? AbortSignal.any([signal, controller.signal, ctrl.signal]) : AbortSignal.any([controller.signal, ctrl.signal]);
      const view = Object.freeze({ ...requestFields(req), signal: joined });
      let raw;
      try {
        raw = await providerDeadline(Promise.resolve().then(() => st.spec.transformRequest(view)), providerTimeoutMs, ctrl, joined);
      } catch (e) {
        const external = joined.aborted && !ctrl.signal.aborted;
        ctrl.abort();
        if (external) throw joined.reason;
        if (e?.name === "RequestRejectedError") throw e;
        throw new RequestRejectedError("provider-error", "Request rejected: credential provider failed");
      }
      patch = validatePatch(raw, req);
    }
    context.assertOpen();
    const headers = st.headers || patch.headers ? { ...(st.headers ?? {}), ...(patch.headers ?? {}) } : null;
    return { url: patch.url ?? req.url, headers, credentials: route.credentials, expiresAtMs: patch.expiresAtMs ?? st.expiresAtMs,
      gen, routeId: route.id };
  }

  /** One shared refresh per (route, credential generation[, object]); see the module header. */
  function refreshOn(route, req, status, attemptedGen, evidence) {
    const st = state.get(route.id);
    if (!st || closed) return Promise.resolve("deny");
    // Someone already refreshed (or rotated headers) since this attempt was signed: just re-sign.
    if (genOf(st, req.url) !== attemptedGen) return Promise.resolve("retry");
    if (!evidence || !st.spec.refresh) return Promise.resolve("deny");
    const okey = route.refreshScope === "object" ? objectKey(req.url) : "";
    const key = `${route.id}\n${attemptedGen}\n${okey}`;
    let pending = refreshes.get(key);
    if (pending) return pending;
    pending = (async () => {
      const ctrl = new AbortController();
      const signal = AbortSignal.any([controller.signal, ctrl.signal]);
      try {
        const view = Object.freeze({ ...requestFields(req), signal });
        const verdict = await providerDeadline(Promise.resolve().then(() => st.spec.refresh(view, status)), providerTimeoutMs, ctrl, signal);
        if (verdict !== "retry" || closed) return "deny";
        // Advance exactly once, unless headers rotated meanwhile (which advanced it already).
        if (genOf(st, req.url) === attemptedGen) {
          if (route.refreshScope === "object") st.objectGens.set(okey, (st.objectGens.get(okey) ?? 0) + 1);
          else st.gen++;
          broadcast({ ...routeState(st), objectKey: route.refreshScope === "object" ? okey : undefined,
            objectGen: route.refreshScope === "object" ? st.objectGens.get(okey) : undefined });
        }
        return "retry";
      } catch {
        ctrl.abort();
        return "deny";
      } finally {
        refreshes.delete(key);
      }
    })();
    refreshes.set(key, pending);
    return pending;
  }

  function routeFor(url, kind) {
    const route = findRoute(routes, url, kind);
    return route && route.access === "protected" ? route : null;
  }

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
    /**
     * Replace the static headers of protected route `routeId` (e.g. a rotated bearer token) and
     * advance its credential generation. A public route is never promoted in place: close the
     * context and create a new one instead. `expiresAtMs` (optional) is the new credential's expiry,
     * the evidence a later 403 needs to trigger `refresh`.
     */
    updateHeaders(routeId, headers, { expiresAtMs } = {}) {
      context.assertOpen();
      const st = state.get(routeId);
      if (!st) throw new TypeError(`Unknown route "${routeId}"`);
      if (st.spec.wire.access !== "protected") {
        throw new TypeError(`Route "${routeId}" is public: a public route is never promoted in place; create a new context`);
      }
      if (expiresAtMs !== undefined && expiresAtMs !== null && !Number.isFinite(expiresAtMs)) throw new TypeError("expiresAtMs must be finite");
      st.headers = normalizeHeaders(headers, (msg) => new TypeError(`Route "${routeId}": ${msg}`)) ?? null;
      st.expiresAtMs = expiresAtMs ?? null;
      st.gen++;
      // As the planners do on a newer route generation: both sides must build one generation.
      st.objectGens.clear();
      broadcast(routeState(st));
    },
    /**
     * A `fetch`-compatible function for caller-thread reads of `kind` (STAC search, GeoParquet,
     * header packs). Protected routes get their headers, credentials and signatures, no redirects
     * and the shared 401/403 refresh; any other destination goes to `fetchImpl` untouched.
     */
    fetcher(kind, fetchImpl = globalThis.fetch) {
      if (!REQUEST_KINDS.includes(kind)) throw new TypeError(`Unknown request kind "${kind}"`);
      return async (input, init) => {
        context.assertOpen();
        init ??= {};
        const raw = typeof input === "string" || input instanceof URL ? String(input) : String(input?.url ?? input);
        let href;
        try { href = parseHref(raw).href; } catch { return fetchImpl(input, init); }
        const route = findRoute(routes, href, kind);
        if (!route) return fetchImpl(input, init);
        const gen = generation;
        const secure = route.access === "protected";
        // Fetch `Request` inheritance: whatever `init` leaves out comes from a `Request` input.
        const from = typeof Request === "function" && input instanceof Request ? input : null;
        const { headers: initHeaders, method: initMethod, body: initBody, signal: initSignal,
          credentials: _c, redirect: _r, cache: _ca, ...rest } = init;
        const engineHeaders = headerRecord(initHeaders !== undefined ? initHeaders : from?.headers);
        const method = String((initMethod !== undefined ? initMethod : from?.method) ?? "GET").toUpperCase();
        const body = initBody !== undefined ? initBody : from ? await requestBody(from) : undefined;
        const callerSignal = initSignal !== undefined ? initSignal : from?.signal;
        // A close aborts the request and its body, even when the caller passed no signal.
        const signal = callerSignal ? AbortSignal.any([callerSignal, controller.signal]) : controller.signal;
        const range = headerValue(engineHeaders, "Range");
        const request = { kind, url: href, method, mode: method === "POST" ? "json" : method === "HEAD" ? "head" : range ? "range" : "whole",
          range, ifMatch: headerValue(engineHeaders, "If-Match"), body: typeof body === "string" ? body : undefined };
        try {
          const response = await authorizedFetch({
            request, engineHeaders,
            init: { ...rest, ...(body !== undefined && body !== null ? { body } : {}) },
            signal, secure, http: route.http, cooldowns,
            ...(secure ? {
              prepare: (r) => prepareOn(route, r, signal),
              refresh: (r, status, prepared, evidence) => refreshOn(route, r, status, prepared.gen, evidence),
            } : {}),
            fetch: (url, opts) => fetchImpl(url, opts),
          });
          // A response completing after close() (e.g. from a fetch that ignored the signal) is dropped.
          if (!context.isCurrent(gen)) {
            await cancelBody(response);
            throw new RequestContextClosedError();
          }
          return response;
        } catch (error) {
          let origin;
          try { origin = new URL(href).origin; } catch {}
          throw withNetwork(error, { kind, method, phase: "headers", origin, requestId: `ct-${scopeId.slice(-8)}-${++requestSerial}` });
        }
      };
    },
    /**
     * Internal: open the MessagePort broker a worker tree reaches this thread's callbacks
     * through. `workerGen` names the worker incarnation; messages from another one are ignored.
     * Returns `{ port, close() }`; transfer `port` to the planner with its `init`.
     */
    openBroker({ workerGen = 1 } = {}) {
      context.assertOpen();
      const { port1, port2 } = new MessageChannel();
      const pending = new Map();
      let open = true;
      const post = (m) => { if (open) { try { port1.postMessage(m); } catch {} } };
      const broker = { post };
      brokers.add(broker);
      const close = () => {
        if (!open) return;
        open = false;
        brokers.delete(broker);
        for (const ctrl of pending.values()) ctrl.abort(new RequestContextClosedError("Request broker closed"));
        pending.clear();
        try { port1.close(); } catch {}
      };
      const off = context.onClose(close);
      // A newly attached planner starts with the origin cooldowns this scope already knows.
      for (const c of cooldowns.active()) post(cooldownMsg(c.origin, c.until, c.status));
      port1.onmessage = async ({ data: m }) => {
        if (!m || typeof m !== "object" || !open) return;
        const key = m.key;
        if (m.type === "cooldown") {
          // A planner (or one of its decoders) was throttled: pause this origin for caller-thread
          // reads and every other attached planner (the sender already knows).
          if (!key || key.scopeId !== scopeId || key.workerGen !== workerGen) return;
          if (typeof m.origin !== "string" || !Number.isFinite(m.until) || (m.status !== 429 && m.status !== 503)) return;
          if (cooldowns.note(m.origin, m.until, m.status, true)) broadcast(cooldownMsg(m.origin, m.until, m.status), broker);
          return;
        }
        if (m.type === "cancel") {
          pending.get(m.requestId)?.abort(new RequestRejectedError("cancelled", "Request cancelled"));
          pending.delete(m.requestId);
          return;
        }
        if (!key || key.scopeId !== scopeId || key.workerGen !== workerGen) return;
        const requestId = key.requestId;
        const req = m.request && typeof m.request.url === "string" && REQUEST_KINDS.includes(m.request.kind)
          ? requestFields(m.request) : null;
        // The worker names the route; this thread re-derives it from the URL and kind.
        const route = req ? routeFor(req.url, req.kind) : null;
        if (!route || route.id !== m.routeId) {
          post({ type: "failed", requestId, error: RPC_ERROR_FIELDS(new RequestRejectedError("unrouted", "Request rejected: route mismatch")) });
          return;
        }
        const ctrl = new AbortController();
        pending.set(requestId, ctrl);
        try {
          if (m.type === "prepare") {
            const prepared = await prepareOn(route, req, ctrl.signal);
            if (pending.get(requestId) === ctrl) post({ type: "prepared", requestId, prepared });
          } else if (m.type === "refresh") {
            const status = m.status === 401 ? 401 : 403;
            const verdict = await refreshOn(route, req, status, String(m.gen), Boolean(m.evidence));
            const st = state.get(route.id);
            // An object-scoped route also reports this object's generation, so a planner that
            // missed the broadcast (attached later) re-signs at the current one.
            const okey = route.refreshScope === "object" ? objectKey(req.url) : null;
            if (pending.get(requestId) === ctrl) post({ type: "refreshed", requestId, verdict, state: okey === null ? routeState(st)
              : { ...routeState(st), objectKey: okey, objectGen: st.objectGens.get(okey) ?? 0 } });
          }
        } catch (e) {
          if (pending.get(requestId) === ctrl) post({ type: "failed", requestId, error: RPC_ERROR_FIELDS(e) });
        } finally {
          if (pending.get(requestId) === ctrl) pending.delete(requestId);
        }
      };
      port1.start?.();
      port1.unref?.();
      return { port: port2, close() { off(); close(); } };
    },
    /** The structured-clonable form posted to workers (routes carry no functions). */
    wire() {
      return { scopeId, generation, providerTimeoutMs, routes: routes.map((r) => {
        const st = state.get(r.id);
        return { ...r, match: r.match ? [...r.match] : null, kinds: r.kinds ? [...r.kinds] : null,
          headers: st.headers ? { ...st.headers } : null, gen: st.gen, expiresAtMs: st.expiresAtMs,
          // Object-scoped refresh generations already advanced in this scope (a new planner
          // must not start at 0 while the broker holds a newer generation).
          objectGens: st.objectGens.size ? Object.fromEntries(st.objectGens) : null };
      }) };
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
