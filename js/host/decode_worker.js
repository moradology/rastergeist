import { CreditPool, deadline, macrotask } from "./scheduler.js";
import { timingTracker, networkSample, responseHeaders, rangeHeaders, rangeReader, parseRetryAfter, MAX_ATTEMPTS } from "./fetch_timing.mjs";
import { JpegFallback, openJpegResources } from "./jpeg_native.js";
import { createByteCache } from "./byte_cache.js";
import { RequestHttpError, classifyResponse, diagnosticUrl, readsObject, redactText, requestErrorFor } from "./redact.js";
import { decoderRequests } from "./request_broker.js";

const CHUNK = 65536;
const text = new TextEncoder();

// Read only the transport instructions selected by the planner. Off-mode
// descriptors have no flagged records and produce no tee messages.
function teeBlocks(view) {
  const blocks = [];
  const count = view.getUint16(6, true);
  for (let i = 0, at = 41 + view.getUint8(40); i < count; i++, at += 52) {
    if (!(view.getUint8(at + 51) & 2)) continue;
    const start = view.getBigUint64(at + 16, true);
    blocks.push({
      start, end: start + BigInt(view.getUint32(at + 24, true)),
      key: [view.getUint32(at, true), view.getUint16(at + 4, true), view.getUint32(at + 8, true)],
      gen: view.getUint32(at + 12, true),
    });
  }
  return blocks.sort((a, b) => a.start < b.start ? -1 : a.start > b.start ? 1 : 0);
}

// copyTo exists on engines which reject requesting a packed RGB output.
async function decoderCaps(env) {
  let frame,
    copyToRGBA = false;
  if (typeof env.VideoFrame === "function") {
    try {
      frame = new env.VideoFrame(new Uint8Array([128, 128, 128, 128, 128, 128]), {
        format: "I420",
        codedWidth: 2,
        codedHeight: 2,
        timestamp: 0,
      });
      await frame.copyTo(new Uint8Array(16), { format: "RGBA" });
      copyToRGBA = true;
    } catch {
      /* The native plane layout remains available. */
    } finally {
      frame?.close();
    }
  }
  return {
    imageDecoder: typeof env.ImageDecoder === "function",
    decompressionStream: typeof env.DecompressionStream === "function",
    copyToRGBA,
  };
}

/** Bind a dedicated worker or a handed-off MessagePort to a private WASM instance. */
export function serveDecoder(port, env = globalThis) {
  // Access scopes the planner closed: their fetches fail at once and never touch L2.
  const closedScopes = new Set();
  let x,
    dec,
    scratch,
    hdr,
    epoch,
    worker,
    credits,
    slabBytes,
    draining,
    closed = false;
  let fixedBytes = 0,
    peakUsed = 0;
  let plannerOrigin = 0,
    lastYield = performance.now(),
    overruns = 0;
  let diskCacheMode = "off",
    byteCache = createByteCache({ mode: "off" }, env);
  const requests = new Map(),
    jpeg = new JpegFallback(),
    timings = timingTracker(performance);
  const post = (m, transfer = []) => port.postMessage({ worker, epoch, ...m }, transfer);
  // Protected reads are prepared by the planner (which owns the route state and the caller-thread
  // broker); replies arrive as `authReply`, never behind this lane's strip traffic.
  const auth = decoderRequests((m) => post(m));
  const heap = (ptr, n) => new Uint8Array(x.memory.buffer, ptr, n);
  function withBytes(bytes, fn) {
    const p = bytes.length > CHUNK ? x.rg_alloc(bytes.length) : scratch;
    if (!p) throw new Error("decoder allocation failed");
    try {
      heap(p, bytes.length).set(bytes);
      return fn(p, bytes.length);
    } finally {
      if (p !== scratch) x.rg_free(p, bytes.length);
    }
  }
  function keyPtr(key) {
    new Uint32Array(x.memory.buffer, hdr + 64, 3).set(key);
    return hdr + 64;
  }
  async function yieldIfSpent() {
    if (performance.now() - lastYield >= 4) {
      await new Promise(macrotask);
      lastYield = performance.now();
    }
  }
  async function exportEvents() {
    while (!closed) {
      await yieldIfSpent();
      if (closed) return;
      const kind = x.rg_dec_next(dec, credits.size ? slabBytes : 0, hdr);
      if (kind < 0) throw new Error("invalid decoder event");
      if (!kind) {
        if (!credits.size && requests.size) {
          await credits.wait();
          continue;
        }
        return;
      }
      const h = new DataView(x.memory.buffer, hdr, 64);
      const u = (i) => h.getUint32(4 * i, true);
      const fetchId = h.getBigUint64(0, true),
        key = [u(2), u(3), u(4)],
        gen = u(5);
      const msg = { fetchId, key, gen };
      const r = requests.get(fetchId);
      if (!r) throw new Error("orphan decoder event");
      if (kind === 4) {
        r.cursor = h.getBigUint64(56, true);
        if (r.cursor - r.reported >= 262144n || r.cursor === r.end) {
          post({ type: "progress", fetchId, cursor: r.cursor });
          r.reported = r.cursor;
        }
      } else if (kind === 3) {
        post({ type: "block", ...msg, end: u(8), rows: u(7), cursor: r.cursor });
      } else if (kind === 1) {
        const slab = credits.take(),
          byteLen = x.rg_dec_rows_len(dec);
        const rowStart = u(6),
          rows = u(7);
        new Uint8Array(slab, 0, byteLen).set(heap(x.rg_dec_rows_ptr(dec), byteLen));
        x.rg_dec_ack(dec);
        post({ type: "strip", ...msg, rowStart, rows, byteLen, cursor: r.cursor, slab }, [slab]);
      } else {
        const spec = { width: u(9), height: u(10), spp: u(11), photometric: u(12) };
        const bytes = heap(x.rg_dec_rows_ptr(dec), x.rg_dec_rows_len(dec)).slice();
        x.rg_dec_ack(dec);
        let pixels;
        try {
          pixels = await jpeg.decode(key, bytes, spec, { env, wasm: x, signal: r.ctrl.signal });
        } catch {
          if (requests.get(fetchId) === r && !r.ctrl.signal.aborted && r.epoch === epoch) {
            post({ type: "jpegFallback", ...msg });
            x.rg_dec_fallback_zune(dec, keyPtr(key), gen);
          }
          continue;
        }
        const stride = spec.width * spec.spp;
        for (let rowStart = 0; rowStart < spec.height && requests.get(fetchId) === r;) {
          await yieldIfSpent();
          if (requests.get(fetchId) !== r) break;
          if (stride > slabBytes) {
            const slab = new ArrayBuffer(stride);
            new Uint8Array(slab).set(pixels.subarray(rowStart * stride, rowStart * stride + stride));
            post(
              { type: "strip", ...msg, rowStart, rows: 1, byteLen: stride, cursor: r.cursor, slab, jumbo: true },
              [slab]
            );
            rowStart += 1;
            continue;
          }
          while (!credits.size && requests.get(fetchId) === r) await credits.wait();
          if (requests.get(fetchId) !== r) break;
          const slab = credits.take();
          const rows = Math.min(Math.floor(slab.byteLength / stride), spec.height - rowStart);
          const byteLen = rows * stride;
          new Uint8Array(slab, 0, byteLen).set(
            pixels.subarray(rowStart * stride, rowStart * stride + byteLen)
          );
          post({ type: "strip", ...msg, rowStart, rows, byteLen, cursor: r.cursor, slab }, [slab]);
          rowStart += rows;
        }
        if (requests.get(fetchId) === r) x.rg_dec_external_done(dec, keyPtr(key), gen);
      }
    }
  }
  function drain() {
    return (draining ??= exportEvents().finally(() => {
      draining = null;
    }));
  }
  async function fetchRange(m) {
    const b = new DataView(m.desc),
      start = b.getBigUint64(24, true),
      end = b.getBigUint64(32, true);
    const fetchId = withBytes(new Uint8Array(m.desc), (p, n) => x.rg_dec_begin(dec, p, n));
    peakUsed = Math.max(peakUsed, fixedBytes + x.rg_dec_used(dec));
    if (fetchId !== m.fetchId || fetchId < 0n) throw new Error("invalid fetch descriptor");
    const ctrl = new AbortController(),
      r = { ctrl, epoch, cursor: start, reported: start, end };
    requests.set(fetchId, r);
    const href = new URL(m.url, env.location?.href);
    const bypassL2 = Boolean(m.bypassL2 || m.noStore || diskCacheMode === "off");
    const tees = teeBlocks(b);
    let firstTee = 0, wire = start;
    let started, ticket, headersAt, cause, writer = null, transportSource = "http", diagnostic = null;
    // One logical read: at most MAX_ATTEMPTS physical attempts across refresh, throttling and resume,
    // with one retry count, wait allowance and refresh shared by the suffix resume.
    const budget = { used: 0, max: MAX_ATTEMPTS, transient: 0, waited: 0, refreshed: false };
    const http = m.http ?? null;
    let phase = "headers";
    const kind = m.auth?.kind ?? "raster";
    const rejected = (status) => new RequestHttpError(
      status === 200 ? "range-ignored" : status === 416 ? "range-unavailable" : status === 206 ? "range-invalid" : "http",
      { status, phase: "headers", attempt: budget.used || 1, message: "range response rejected (" + status + ")" });
    const expire = (e) => ctrl.abort(e);
    async function ingestChunk(value, onAccepted) {
      let lastFlush = performance.now(), copied = -1;
      for (let offset = 0; offset < value.length;) {
        await yieldIfSpent();
        if (requests.get(fetchId) !== r) return false;
        const part = value.subarray(offset, offset + Math.min(CHUNK, slabBytes));
        if (firstTee < tees.length && copied !== offset) {
          const limit = wire + BigInt(part.length);
          while (firstTee < tees.length && tees[firstTee].end <= wire) firstTee++;
          for (let j = firstTee; j < tees.length && tees[j].start < limit; j++) {
            const t = tees[j];
            const lo = wire > t.start ? wire : t.start;
            const hi = limit < t.end ? limit : t.end;
            if (hi <= lo) continue;
            while (!credits.size && requests.get(fetchId) === r) await credits.wait();
            if (requests.get(fetchId) !== r) return false;
            const byteLen = Number(hi - lo), slab = credits.take();
            new Uint8Array(slab, 0, byteLen).set(part.subarray(Number(lo - wire), Number(hi - wire)));
            post({ type: "tee", fetchId, key: t.key, gen: t.gen, at: Number(lo - t.start), byteLen, slab }, [slab]);
          }
          copied = offset;
        }
        const rc = withBytes(part, (p, n) => x.rg_dec_ingest(dec, fetchId, p, n));
        if (rc < 0) throw new Error("range ingest rejected");
        if (rc === 0) {
          onAccepted?.(part);
          offset += part.length;
          if (tees.length) wire += BigInt(part.length);
        }
        else overruns++;
        // An accepted chunk may have a staged compressed suffix. The
        // actor refuses the next input without consuming a byte until
        // credits advance the window. Retry at precisely the same offset.
        if (rc === 1 || !credits.size || offset === value.length || performance.now() - lastFlush >= 2) {
          await drain();
          lastFlush = performance.now();
        }
        if (requests.get(fetchId) !== r) return false;
      }
      return true;
    }
    // Protected objects appear in no diagnostic; public ones by origin + path only.
    const diag = diagnosticUrl(href.href, m.auth ? "protected" : m.scope?.access);
    let scope = m.scope && closedScopes.has(m.scope.scopeId) ? { ...m.scope, partition: null } : m.scope;
    const requestOf = (headers, reason) => ({ kind, url: href.href, method: "GET", mode: "range",
      range: headers.Range, ifMatch: headers["If-Match"], reason });
    const firstHeaders = rangeHeaders(start, end - 1n, m.validator,
      href.origin === env.location?.origin || Boolean(http?.crossOriginIfMatch));
    const bypass = () => { scope = { ...scope, partition: null, bypassed: scope.partition }; };
    // A hook may do more than sign: from then on this read neither uses nor fills L2.
    const onPrepared = (prepared) => {
      if (!scope?.partition || readsObject(prepared, scope.logicalUrl)) return;
      bypass();
      writer?.abort();
      writer = null;
    };
    let ahead = null;
    try {
      if (m.scope && closedScopes.has(m.scope.scopeId)) throw new Error("access scope closed");
      if (!bypassL2 && scope?.partition && m.auth?.hooked) {
        ahead = auth.prepare(m.auth, requestOf(firstHeaders, "initial"), { signal: ctrl.signal, fetchId: String(fetchId) });
        // A failed signature fails the request below, which awaits it again.
        await ahead.then(onPrepared, bypass);
        if (requests.get(fetchId) !== r) return;
      }
      let hit = null;
      if (!bypassL2) {
        hit = await byteCache.lookup({
          url: href.href,
          revision: m.revision ?? null,
          scope,
          start,
          end,
          validator: m.validator,
          signal: ctrl.signal,
        });
        if (requests.get(fetchId) !== r) return;
      }
      if (hit) {
        transportSource = "l2";
        const headers = { ...hit.headers, fetchId };
        const { crStart, crEnd, len, validator } = headers;
        post({ type: "headers", ...headers, transportSource: "l2", t: performance.now() + performance.timeOrigin - plannerOrigin });
        if (
          withBytes(text.encode(validator ?? ""), (p, n) =>
            x.rg_dec_response(dec, fetchId, 206, headers.completeLength ?? 0n,
              crStart ?? 0n, crEnd ?? 0n, len != null, len ?? 0n, p, n)
          ) < 0
        )
          throw new Error("range response rejected (206)");
        if (!await ingestChunk(hit.bytes)) return;
        if (x.rg_dec_end(dec, fetchId, 1) < 0) throw new Error("truncated range response");
        await drain();
        return;
      }
      started = performance.now();
      const timed = (p) => deadline(p, m.headerMs, "headers", diag, expire);
      const request = (headers, reason = "initial") => {
        // A protected route: signed per exact range (and again per suffix resume), no redirects,
        // and a 401/403 never reaches the decoder. A configured public route skips signing.
        const req = requestOf(headers, reason);
        const opts = { fetch: (target, init) => env.fetch(target, init), engineHeaders: headers, signal: ctrl.signal,
          fetchId: String(fetchId), http, budget, attemptTimeout: timed, onDiscard: () => { m.measure = false; },
          ahead: reason === "initial" ? ahead : null, onPrepared };
        if (m.auth) return auth.fetch(m.auth, req, { ...opts, init: {} });
        if (http) return auth.direct(req, { ...opts, init: { cache: "no-store" } });
        budget.used++;
        // Avoid Chromium HTTP cache locking across same-URL ranges (and never cache protected bytes).
        return timed(env.fetch(href, { headers, cache: "no-store", signal: ctrl.signal }));
      };
      const pending = request(firstHeaders);
      ticket = timings.track(href.href, started, performance.now());
      const response = await pending;
      if (requests.get(fetchId) !== r) return;
      headersAt = performance.now();
      // A readable 401/403/429/503 is classified before any header is parsed, the L2 cache is
      // touched or the engine hears of it: never a validator change.
      const denied = classifyResponse(response, budget.used,
        parseRetryAfter(response.headers?.get?.("Retry-After") ?? null));
      if (denied) {
        try { await response.body?.cancel(); } catch {}
        throw denied;
      }
      const headers = responseHeaders(response, fetchId, start, end - 1n, { strictRange: http?.rangeMode === "strict" });
      const { crStart, crEnd, len, validator } = headers;
      // Only a successful read can pin: an error response removes the pin, so the next cached read
      // checks the live object. So does a read that bypassed L2: what it read may be another object.
      const served = response.status === 200 || response.status === 206;
      const partition = scope?.partition ?? scope?.bypassed;
      if (partition) {
        byteCache.pin({ scope: { ...scope, partition }, revision: m.revision ?? null,
          validator: served && scope.partition ? validator : null, completeLength: headers.completeLength });
      }
      if (response.status === 412 || (m.validator && validator && validator !== m.validator)) {
        await byteCache.expire?.({ url: href.href, revision: m.revision ?? null, scope });
        if (requests.get(fetchId) !== r) return;
      }
      const proto = performance.getEntriesByName?.(href.href, "resource")?.at(-1)?.nextHopProtocol;
      post({ type: "headers", ...headers, transportSource: "http", proto, t: headersAt + performance.timeOrigin - plannerOrigin });
      if (
        withBytes(text.encode(validator ?? ""), (p, n) =>
          x.rg_dec_response(dec, fetchId, response.status, headers.completeLength ?? 0n,
            crStart ?? 0n, crEnd ?? 0n, len != null, len ?? 0n, p, n)
        ) < 0
      )
        throw rejected(response.status);
      const spanEnd = crEnd != null ? crEnd + 1n : end;
      const expectedBytes = len != null ? Number(len) : Number(spanEnd - start);
      let writtenBytes = 0;
      if (!bypassL2 && response.status === 206) {
        writer = await byteCache.begin({
          url: href.href,
          revision: m.revision ?? null,
          scope,
          start,
          end: spanEnd,
          headers: response.headers,
          responseHeaders: headers,
          noStore: m.noStore,
          signal: ctrl.signal,
        });
        if (requests.get(fetchId) !== r) {
          writer?.abort();
          writer = null;
          return;
        }
      }
      phase = "body";
      const read = rangeReader(response, headers, ctrl.signal, {
        strictRange: http?.rangeMode === "strict",
        read: reader => deadline(reader.read(), m.idleMs, "body", diag, expire),
        resume(suffix) {
          m.measure = false;
          phase = "resume";
          post({ type: "resumeGet", fetchId });
          // Each physical attempt already carries its own header deadline (`attemptTimeout`):
          // an outer one would also count the resume's throttle sleeps.
          return request(suffix, "resume");
        },
        changed: meta => {
          writer?.abort();
          writer = null;
          void byteCache.expire?.({ url: href.href, revision: m.revision ?? null, scope });
          post({ type: "headers", ...meta, transportSource: "http", proto, t: performance.now() + performance.timeOrigin - plannerOrigin });
        },
      });
      for (;;) {
        const { done, value } = await read();
        if (requests.get(fetchId) !== r) return;
        if (done) break;
        if (!await ingestChunk(value, part => {
          if (writer) {
            writer.append(part);
            writtenBytes += part.length;
          }
        })) return;
      }
      if (x.rg_dec_end(dec, fetchId, 1) < 0) {
        throw new RequestHttpError("truncated", { phase, attempt: budget.used, message: "truncated range response" });
      }
      if (writer) {
        const w = writer;
        writer = null;
        if (writtenBytes === expectedBytes) void Promise.resolve(w.commit()).catch(() => {});
        else w.abort();
      }
      await drain();
    } catch (e) {
      writer?.abort();
      writer = null;
      if (requests.get(fetchId) !== r) return;
      const failure = ctrl.signal.reason ?? e;
      cause = failure?.message ?? String(e);
      diagnostic = requestErrorFor(failure, { phase, kind, method: "GET", attempt: budget.used || 1 });
      if (e instanceof TypeError) cause = "network or CORS error: " + cause;
      cause = redactText(cause, diag === "[protected]" ? new Set([href.origin + href.pathname]) : undefined);
      ctrl.abort();
      x.rg_dec_cancel(dec, fetchId);
    } finally {
      writer?.abort();
      writer = null;
      if (requests.get(fetchId) === r) {
        const entry = ticket && timings.entry(ticket);
        const sample =
          transportSource !== "l2" &&
          m.measure &&
          networkSample(
            entry,
            href.origin === env.location?.origin,
            started,
            headersAt,
            performance.now(),
            true // Range requests always bypass the HTTP cache.
          );
        if (sample) {
          sample.start = Math.round(sample.start + performance.timeOrigin - plannerOrigin);
          sample.end = Math.round(sample.end + performance.timeOrigin - plannerOrigin);
        }
        requests.delete(fetchId);
        post({
          type: "end",
          fetchId,
          ok: !cause,
          cause,
          diagnostic,
          transportSource,
          sample,
          proto: transportSource === "l2" ? undefined : entry?.nextHopProtocol,
          l2: byteCache.diagnostics(),
          used: fixedBytes + x.rg_dec_used(dec),
          peakUsed,
          reserved: x.rg_dec_reserved(dec),
          memBytes: x.memory.buffer.byteLength,
          overruns,
          ...openJpegResources(),
        });
        if (!requests.size) flushL2();
      }
      if (ticket) timings.release(ticket);
    }
  }
  function cancel(id, oldEpoch) {
    requests.get(id)?.ctrl.abort();
    const removed = requests.delete(id);
    credits.wake();
    const freed = x.rg_dec_cancel(dec, id);
    post({ type: "cancelled", epoch: oldEpoch, fetchId: id, freed, l2: byteCache.diagnostics() });
    // Cancellation can retire the last request while its committed span is
    // awaiting the final drain (or after an earlier request committed).
    if (removed && !requests.size) flushL2();
  }
  // A flush settles after the `end`/`cancelled` that triggered it carried its diagnostics: the
  // flush's write outcome (drops, quota backoff, a retired writer) is sent once it is known.
  function postDiagnostics() {
    if (closed) return;
    try {
      post({ type: "diskCacheDiagnostics", l2: byteCache.diagnostics() });
    } catch {}
  }
  function flushL2() {
    if (diskCacheMode === "off") return;
    void Promise.resolve(byteCache.flush()).then(postDiagnostics, postDiagnostics);
  }
  async function receive(m) {
    if (m.type === "hello") {
      x = (await WebAssembly.instantiate(m.module, {})).exports;
      if (!(x.memory.buffer instanceof ArrayBuffer))
        throw new Error("decoder requires ordinary linear memory");
      if (x.rg_abi_version() !== 6) throw new Error("decoder ABI mismatch");
      worker = m.worker;
      epoch = m.epoch;
      plannerOrigin = m.timeOrigin;
      slabBytes = m.slabBytes;
      diskCacheMode = m.diskCache ?? "off";
      byteCache = createByteCache({
        mode: diskCacheMode,
        maxBytes: m.diskCacheBytes ?? (256 << 20),
        writerMode: "sync",
      }, env);
      credits = new CreditPool(m.slabs, m.slabBytes);
      fixedBytes = CHUNK + 80 + slabBytes * m.slabs.length;
      dec = x.rg_dec_new(m.budget - slabBytes * m.slabs.length, m.windowRows);
      scratch = x.rg_alloc(CHUNK);
      hdr = x.rg_alloc(80);
      if (!dec || !scratch || !hdr) throw new Error("decoder allocation failed");
      x.rg_dec_reset(dec, epoch);
      post({ type: "ready", caps: await decoderCaps(env), memBytes: x.memory.buffer.byteLength });
    } else if (m.type === "authReply") {
      auth.receive(m);
    } else if (m.type === "cooldown") {
      auth.cooldown(m);
    } else if (m.type === "credit") {
      for (const slab of m.slabs) credits.put(slab);
    } else if (m.type === "closeScope") {
      // Fence a closed access scope: no pin survives, no late write lands, nothing streams on.
      closedScopes.add(m.scopeId);
      byteCache?.closeScope?.(m.scopeId);
      for (const id of [...requests.keys()]) cancel(id, epoch);
    } else if (m.type === "clearDiskCache") {
      try {
        if (diskCacheMode !== "off") await byteCache.clear();
        post({ type: "diskCacheCleared", seq: m.seq, l2: byteCache.diagnostics() });
      } catch (e) {
        post({ type: "diskCacheCleared", seq: m.seq, error: e?.message ?? String(e), l2: byteCache.diagnostics() });
      }
    } else if (m.type === "reset" || m.type === "bye") {
      if (m.epoch < epoch) return;
      for (const id of requests.keys()) cancel(id, epoch);
      epoch = m.epoch;
      jpeg.clear();
      credits.wake();
      x.rg_dec_reset(dec, epoch);
      if (m.type === "bye") {
        if (closed) return;
        closed = true;
        auth.close();
        try {
          if (diskCacheMode !== "off") await byteCache.flush();
        } catch {
          // Best-effort L2 flush before shutdown.
        }
        x.rg_free(hdr, 80);
        x.rg_free(scratch, CHUNK);
        x.rg_dec_free(dec);
        try {
          post({ type: "byeAck" });
        } finally {
          port.close?.();
        }
      }
    } else if (m.epoch === epoch) {
      if (m.type === "fetch") await fetchRange(m);
      if (
        m.type === "tables" &&
        withBytes(new Uint8Array(m.bytes), (p, n) => x.rg_dec_tables(dec, m.source, m.ifd, p, n)) < 0
      )
        throw new Error("decoder rejected JPEG tables");
      if (m.type === "cancel") cancel(m.fetchId, epoch);
      if (m.type === "extend") {
        x.rg_dec_extend(dec, keyPtr(m.key), m.gen, m.stopRow);
        await drain();
      }
    }
  }
  let initialized;
  port.onmessage = ({ data }) => {
    if (data.type === "hello") initialized = receive(data);
    (data.type === "hello" ? initialized : Promise.resolve(initialized).then(() => receive(data))).catch(
      (e) => post({ type: "lost", cause: e.message })
    );
  };
  port.start?.();
}
if (typeof self !== "undefined" && typeof document === "undefined") {
  self.onmessage = ({ data }) => {
    if (data.type === "decodePort") serveDecoder(data.port);
    else {
      serveDecoder(self);
      self.onmessage({ data });
    }
  };
}
