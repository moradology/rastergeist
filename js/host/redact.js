// Source-level redaction and logical source identity.
//
// Diagnostics, telemetry, error messages and share links carry at most a redacted URL:
// `origin + pathname`, never a query, fragment or userinfo. Protected URLs (those of a
// protected access route, or any URL that carries credentials) are omitted entirely.
// Raw server bodies, request headers, validators and hook error strings never reach a
// diagnostic: callers report a status code or a fixed phrase instead.
//
// Logical identity separates *which object* a URL names from *how the request was
// authorized*: the path plus its version selectors (S3 `versionId`, Azure
// `versionid`/`snapshot`, GCS `generation`). A rotated signature keeps the logical identity;
// a different version does not. `identityKey` mirrors `identity_key` in
// `crates/rg-session/src/registry.rs` byte for byte.

/** Query parameter names that carry credentials or signatures (case-insensitive). */
export const SIGNED_PARAM = /^(x-amz-signature|x-amz-credential|x-amz-security-token|x-goog-signature|x-goog-credential|sig|signature|policy|key-pair-id|awsaccesskeyid|token|access_token|id_token|api_key|apikey|x-api-key|secret|password|auth|authorization|credential)$/i;

/** Query parameter names that select a distinct object version (case-insensitive). */
export const VERSION_PARAMS = Object.freeze(["versionid", "generation", "snapshot"]);

const isVersionParam = (name) => VERSION_PARAMS.includes(String(name).toLowerCase());

function parse(url, base) {
  try {
    return base === undefined ? new URL(String(url)) : new URL(String(url), base);
  } catch {
    try { return new URL(String(url), globalThis.location?.href); } catch { return null; }
  }
}

/** True when `url` carries userinfo or a credential/signature query parameter. */
export function hasCredentials(url, base) {
  const u = parse(url, base);
  if (!u) return /[?&](x-amz-signature|x-goog-signature|sig|signature|token)=/i.test(String(url)) ||
    /^[a-z][a-z0-9+.-]*:\/\/[^/?#]*@/i.test(String(url));
  if (u.username || u.password) return true;
  for (const name of u.searchParams.keys()) if (SIGNED_PARAM.test(name)) return true;
  return false;
}

/**
 * A URL safe for diagnostics: `origin + pathname`, without query, fragment or userinfo.
 * Unparseable input is cut at its first `?`/`#` and stripped of a userinfo prefix.
 */
export function redactUrl(url, base) {
  const u = parse(url, base);
  if (!u) {
    return String(url ?? "").split(/[?#]/, 1)[0].replace(/^([a-z][a-z0-9+.-]*:\/\/)[^/@]*@/i, "$1");
  }
  if (u.protocol === "blob:" || u.protocol === "data:") return u.protocol;
  return u.origin === "null" ? u.protocol : u.origin + u.pathname;
}

/** The diagnostic form of `url` under `access`: omitted ("[protected]") or redacted. */
export function diagnosticUrl(url, access = "public") {
  return access === "protected" || hasCredentials(url) ? "[protected]" : redactUrl(url);
}

const URL_IN_TEXT = /\b[a-z][a-z0-9+.-]*:\/\/[^\s"'<>()`]+/gi;

/**
 * Redact every URL embedded in free text (error messages from fetch, timeouts, engines): a URL
 * with credentials, or whose redacted form is in `protectedUrls`, becomes "[protected]"; any
 * other keeps only its origin and path.
 */
export function redactText(text, protectedUrls) {
  return String(text ?? "").replace(URL_IN_TEXT, (match) => {
    const trail = /[.,;:!]+$/.exec(match)?.[0] ?? "";
    const url = trail ? match.slice(0, -trail.length) : match;
    const bare = redactUrl(url);
    return (hasCredentials(url) || protectedUrls?.has(bare) ? "[protected]" : bare) + trail;
  });
}

/**
 * Logical identity of a raw URL string: the part before `?`/`#` plus the sorted version
 * selectors. Mirrors the engine's `identity_key` (header-pack claims and source identity).
 */
export function identityKey(href) {
  const s = String(href);
  const noHash = s.slice(0, s.includes("#") ? s.indexOf("#") : s.length);
  const q = noHash.indexOf("?");
  if (q < 0) return noHash;
  const kept = noHash.slice(q + 1).split("&").filter((pair) => isVersionParam(pair.split("=", 1)[0]));
  if (!kept.length) return noHash.slice(0, q);
  kept.sort();
  return noHash.slice(0, q) + "?" + kept.join("&");
}

/**
 * Logical source URL: the parsed HTTP(S) URL without userinfo, fragment, signatures or any
 * other query parameter except the version selectors. Null for unparseable input.
 */
export function logicalUrl(url, base) {
  const u = parse(url, base);
  if (!u) return null;
  return identityKey(u.origin + u.pathname + u.search);
}

/** True when the URL names a specific object version (S3, GCS or Azure selectors). */
export function isVersioned(url, base) {
  const u = parse(url, base);
  if (!u) return false;
  for (const name of u.searchParams.keys()) if (isVersionParam(name)) return true;
  return false;
}
