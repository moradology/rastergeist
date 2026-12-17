# CORS deployment checklist

Rastergeist reads COG ranges, STAC catalogs, GeoParquet footers and header packs straight from the
browser. A cross-origin server must therefore answer the CORS preflight and expose the response
headers the reader depends on. Most "network-or-cors" `requestError`s are one missing item below.

## Checklist

Apply to the object store or gateway, **and to its error responses** (`401`, `403`, `404`, `412`,
`416`, `429`, `503`): a browser hides a response without CORS headers, so a throttled or denied read
looks like an opaque network failure (`code: "network-or-cors"`, no status).

| Header | Value | Why |
| --- | --- | --- |
| `Access-Control-Allow-Origin` | your app origin (or `*` for public data) | Required for any cross-origin read. `*` cannot be combined with credentials. |
| `Access-Control-Allow-Methods` | `GET, HEAD` (plus `POST` for a STAC `/search`) | Preflight for ranges and searches. |
| `Access-Control-Allow-Headers` | `Range, If-Match, Authorization, Content-Type` | `Range` and `If-Match` trigger a preflight, as do `Authorization` and other routed headers. List every header your `transformRequest` adds. `If-Match` is needed even without `http.crossOriginIfMatch` (see below). |
| `Access-Control-Expose-Headers` | `Content-Range, Content-Length, ETag, Last-Modified, Accept-Ranges, Retry-After` | Without `Content-Range` a `206` cannot be verified (strict `rangeMode` rejects it); without `ETag` a changed object cannot be detected; without `Retry-After` throttling falls back to backoff. |
| `Access-Control-Allow-Credentials` | `true` only when a route uses `credentials: "include"` | Then `Allow-Origin` must be the exact origin, and `Allow-Headers`/`Expose-Headers` cannot be `*`. |
| `Access-Control-Max-Age` | `600` or more | Fewer preflights per range. |
| `Vary` | `Origin` | Keeps shared caches from serving one origin's CORS headers to another. |

Also verify that the server honors `Range` (`206` with `Content-Range`, never a `200` of the whole
object), returns a strong `ETag`, and sends `Retry-After` on `429`/`503`.

`http.crossOriginIfMatch` governs only the *initial* cross-origin range request. A suffix resume (one
re-request of the unread tail after a body is cut off) always sends `If-Match` with the object's
strong `ETag`, cross-origin too, so a server whose preflight does not allow `If-Match` turns every
resume into a `network-or-cors` failure. An object with only `Last-Modified` (no strong `ETag`) is
never resumed: `Last-Modified` cannot prove the tail belongs to the same object, so an interrupted
body fails as `truncated`.

## Providers

- **Amazon S3**: bucket *Permissions → CORS*: `AllowedOrigins`, `AllowedMethods: ["GET","HEAD"]`,
  `AllowedHeaders: ["Range","If-Match","Authorization"]`, `ExposeHeaders:
  ["Content-Range","Content-Length","ETag","Accept-Ranges","Retry-After"]`. S3 sends the CORS headers
  on errors only when the request carries an `Origin` matching a rule. Requester-pays buckets need
  their `x-amz-request-payer` header added by a route and listed in `AllowedHeaders`.
- **Google Cloud Storage**: `gsutil cors set` with `origin`, `method: ["GET","HEAD"]`,
  `responseHeader: ["Content-Range","Content-Length","ETag","Accept-Ranges","Retry-After","Range","If-Match","Authorization"]`
  and `maxAgeSeconds`. Use the `storage.googleapis.com` / `<bucket>.storage.googleapis.com` host that
  your signed URLs name; CORS is not applied on the legacy `commondatastorage` host.
- **Azure Blob Storage / Planetary Computer**: Storage account *Resource sharing (CORS)* for the Blob
  service: allowed methods `GET,HEAD`, allowed headers `range,if-match,authorization,x-ms-*`, exposed
  headers `content-range,content-length,etag,accept-ranges,retry-after`. A SAS token travels in the
  query string; let a route's `transformRequest` sign it (`refresh` renews an expired token), never
  embed it in the source URL you share.
- **STAC gateways (APIs, tile proxies, signing services)**: allow `POST` and `Content-Type` for
  `/search`, expose `Retry-After`, and put the CORS headers on the gateway's own `429`/`503` as well as
  on upstream pass-through. An API gateway that rate-limits before the CORS middleware runs is the usual
  cause of throttling that surfaces as `network-or-cors`.

## Reading the diagnostics

`client.on("requestError", fn)` and `layer.on("requestError", fn)` report one redacted `RequestError`
per failed read; STAC and catalog errors carry the same object as `error.network`.

| `code` | Usual cause |
| --- | --- |
| `network-or-cors` | Missing CORS headers (also on error responses), DNS/TLS failure, offline. The browser hides the status; none is reported. |
| `rate-limited`, `unavailable` | `429`/`503` after the route's retries (`http.maxTransientRetries`, `http.maxWaitMs`). `retryAfterMs` is set when the server's `Retry-After` (or the origin's shared cooldown) exceeded the remaining wait. |
| `unauthorized`, `forbidden` | `401`/`403` the route could not refresh. |
| `range-ignored` | A `200` answered a range request: the server or CDN ignores `Range`. |
| `range-invalid` | A `206` without a readable `Content-Range` (not exposed, or malformed). |
| `range-unavailable` | `416`: the range is outside the object. |
| `truncated`, `source-changed` | The body ended early, or the object changed (`ETag`) while it was read. |
| `timeout`, `provider`, `http` | Headers or body stalled; `transformRequest`/`refresh` failed; any other status. |

## Route policy

```js
createRequestContext({ routes: [{
  id: "tiles", origin: "https://data.example.com", access: "public",
  http: { maxTransientRetries: 2, maxWaitMs: 8000, rangeMode: "strict", crossOriginIfMatch: false },
}] });
```

Configured routes retry a `429`/`503` on foreground `GET`/`HEAD` reads, honoring `Retry-After`
(seconds or HTTP-date), otherwise a capped exponential backoff with full jitter. Every `429`/`503`,
retried or not, opens a cooldown shared by every read of that origin in the scope: catalog reads on
the caller thread and every client, layer and decode worker bound to the same `RequestContext`. One
logical read spends at most four physical attempts across credential refresh, throttle retries and
suffix resume, and its retries, `maxWaitMs` and single refresh cover the resume too. `404`, `412`, `416`, changed objects
and `POST` are never retried. Reads that no route owns keep a single attempt.
