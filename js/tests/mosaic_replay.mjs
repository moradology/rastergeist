// A recording contains public STAC responses and sparse, versioned COG ranges.
// Replays can split or coalesce a recorded range but never fill a hole with zeros.
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import assert from "node:assert/strict";

const hash = (value) => createHash("sha256").update(value).digest("hex");

export function sliceRanges(parts, start, end) {
  const buffers = [];
  let cursor = start;
  for (const part of parts) {
    if (part.start > cursor) break;
    if (part.end <= cursor) continue;
    buffers.push(part.bytes.subarray(cursor - part.start, end - part.start));
    cursor = Math.min(part.end, end);
    if (cursor === end) return Buffer.concat(buffers);
  }
  return null;
}

export async function recording(dir, record) {
  const manifest = join(dir, "manifest.json");
  if (record) await mkdir(dir, { recursive: true });
  const entries = record ? [] : JSON.parse(await readFile(manifest, "utf8"));
  const assets = new Map();
  function add(entry, bytes) {
    const { key, headers, start = 0 } = entry;
    const parts = assets.get(key) ?? [];
    if (parts.length) {
      for (const field of ["etag", "last-modified"]) {
        assert.equal(headers[field], parts[0].headers[field], "Mixed asset versions");
      }
      assert.equal(entry.size, parts[0].size, "Mixed asset sizes");
      for (const part of parts) {
        const lo = Math.max(part.start, start),
          hi = Math.min(part.end, start + bytes.length);
        if (lo < hi)
          assert.ok(
            bytes.subarray(lo - start, hi - start).equals(part.bytes.subarray(lo - part.start, hi - part.start)),
            "Conflicting recorded bytes",
          );
      }
    }
    parts.push({ ...entry, start, end: start + bytes.length, bytes });
    parts.sort((a, b) => a.start - b.start);
    assets.set(key, parts);
  }
  for (const entry of entries) {
    assert.match(entry.digest, /^[a-f0-9]{64}$/);
    const bytes = await readFile(join(dir, entry.digest));
    assert.equal(hash(bytes), entry.digest, "Damaged recording");
    add(entry, bytes);
  }

  async function serve(route) {
    const req = route.request();
    const key = hash(JSON.stringify([req.method(), req.url(), req.postData()]));
    const raw = req.headers().range;
    const range = raw?.match(/^bytes=(\d+)-(\d+)$/);
    if (raw && !range) throw Error("Unexpected range " + raw);
    const parts = assets.get(key);
    if (parts) {
      const { headers, size } = parts[0];
      // A recorded fragment cannot satisfy a whole-object GET, even when
      // method, URL and body match. Catalog responses have no range size.
      if (!!range !== (size !== undefined)) throw Error("Replay request type changed");
      if (!range) return route.fulfill({ status: 200, headers, body: parts[0].bytes });
      const start = Number(range[1]),
        end = Math.min(size, Number(range[2]) + 1);
      const body = sliceRanges(parts, start, end);
      if (body) {
        return route.fulfill({
          status: 206,
          body,
          headers: { ...headers, "content-range": `bytes ${start}-${end - 1}/${size}` },
        });
      }
    }
    if (!record) throw Error("Incomplete replay " + key.slice(0, 12) + " " + (raw ?? req.method()));
    const response = await route.fetch({ timeout: 45000 });
    try {
      assert.equal(response.status(), range ? 206 : 200, "Unexpected response for " + new URL(req.url()).host);
      const bytes = await response.body();
      const headers = Object.fromEntries(
        Object.entries(response.headers()).filter(([name]) =>
          ["etag", "last-modified", "content-type", "content-range", "accept-ranges", "cache-control"].includes(
            name,
          ),
        ),
      );
      if (req.method() === "HEAD") headers["content-length"] = response.headers()["content-length"];
      headers["access-control-allow-origin"] = "*";
      headers["access-control-expose-headers"] = "*";
      const entry = { key, headers, digest: hash(bytes) };
      if (range) {
        const match = headers["content-range"]?.match(/^bytes (\d+)-(\d+)\/(\d+)$/);
        assert.ok(match && (headers.etag || headers["last-modified"]), "Unversioned or invalid COG range");
        entry.start = Number(match[1]);
        entry.size = Number(match[3]);
        assert.equal(entry.start, Number(range[1]));
        assert.equal(Number(match[2]) + 1, entry.start + bytes.length);
        assert.equal(entry.start + bytes.length, Math.min(Number(range[2]) + 1, entry.size));
      }
      add(entry, bytes);
      entries.push(entry);
      await writeFile(join(dir, entry.digest), bytes);
      await route.fulfill({ status: response.status(), body: bytes, headers });
    } finally {
      await response.dispose();
    }
  }
  return { serve, save: () => writeFile(manifest, JSON.stringify(entries), { flag: "wx" }) };
}
