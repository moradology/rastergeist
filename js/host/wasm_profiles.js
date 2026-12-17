// Runtime mirror of scripts/wasm-profiles.json (sizes omitted). js/tests/wasm_profiles.test.mjs
// and scripts/build-pages.sh fail when the two disagree.
//
// A client asks for WASM features; the first profile, in this order, whose features cover the
// request is loaded. Every module is checked against its profile's ABI version and capability
// masks before an engine is allocated, so a swapped or stale binary fails startup loudly.

export const WASM_ABI_VERSION = 6;

/** Opt-in Cargo features of `rg-wasm`, in canonical order. */
export const WASM_FEATURES = Object.freeze(["zonal-stats", "contours", "stencils", "format-virtual-zarr", "pixel-grid"]);
/** `init({ analysis: true })` is an alias for these. */
export const ANALYSIS_FEATURES = Object.freeze(["zonal-stats", "contours", "stencils"]);

const profile = (name, basename, features, analysis, source, target) =>
  Object.freeze({ name, basename, features: Object.freeze(features), masks: Object.freeze({ analysis, source, target }) });

/** Selection order: smallest first. */
export const WASM_PROFILES = Object.freeze([
  profile("display", "rg_wasm.wasm", [], 0, 1, 1),
  profile("analysis", "rg_analysis.wasm", [...ANALYSIS_FEATURES], 7, 1, 1),
  profile("full", "rg_full.wasm", [...WASM_FEATURES], 7, 15, 3),
]);

/**
 * The requested features of `init()` options, deduplicated in canonical order. `analysis: true`
 * adds `ANALYSIS_FEATURES`. Throws `TypeError`/`RangeError` on anything else.
 */
export function requestedFeatures(opts) {
  const o = opts && typeof opts === "object" ? opts : {};
  const want = new Set(o.analysis ? ANALYSIS_FEATURES : []);
  if (o.features !== undefined) {
    if (!Array.isArray(o.features)) throw new TypeError("init features must be an array of WASM feature names");
    for (const f of o.features) {
      if (!WASM_FEATURES.includes(f)) {
        throw new RangeError(`Unknown WASM feature ${JSON.stringify(f)}; expected one of ${WASM_FEATURES.join(", ")}`);
      }
      want.add(f);
    }
  }
  return WASM_FEATURES.filter((f) => want.has(f));
}

/** The first profile covering the requested features. Throws when none does. */
export function selectProfile(opts, profiles = WASM_PROFILES) {
  const want = requestedFeatures(opts);
  const hit = profiles.find((p) => want.every((f) => p.features.includes(f)));
  if (!hit) throw new RangeError(`No WASM profile provides features [${want.join(", ")}]`);
  return hit;
}

/**
 * ABI version and capability masks a module reports. An absent optional export means the
 * feature is compiled out: no analysis bits, WebMercator only.
 */
export function moduleMasks(ex) {
  const call = (name, absent) => (typeof ex?.[name] === "function" ? ex[name]() >>> 0 : absent);
  return {
    abi: call("rg_abi_version", null),
    analysis: call("rg_analysis_features", 0),
    source: call("rg_source_capabilities", 0),
    target: call("rg_target_capabilities", 1),
  };
}

/** Throw unless `ex` is exactly `profile`'s module. Returns its masks. */
/** `checkExports`-style wrapper: the mismatch message, or undefined when `ex` is exactly `profile`. */
export function profileMismatch(ex, profile) {
  try {
    verifyModule(ex, profile);
  } catch (err) {
    return err?.message ?? String(err);
  }
}

export function verifyModule(ex, profile) {
  const m = moduleMasks(ex);
  if (m.abi !== WASM_ABI_VERSION) {
    throw new Error(`WASM ABI mismatch for ${profile.basename}: expected ${WASM_ABI_VERSION}, got ${m.abi ?? "none"}`);
  }
  for (const key of ["analysis", "source", "target"]) {
    if (m[key] !== profile.masks[key]) {
      throw new Error(`${profile.basename} is not the "${profile.name}" WASM profile: ${key} mask ${m[key]}, expected ${profile.masks[key]}`);
    }
  }
  return m;
}

/** Typed capability flags from verified masks. */
export function capabilityFlags(m) {
  return {
    zonalStats: (m.analysis & 1) !== 0,
    contours: (m.analysis & 2) !== 0,
    stencils: (m.analysis & 4) !== 0,
    kerchunk: (m.source & 3) === 3,
    icechunk: (m.source & 13) === 13,
    pixelGrid: (m.target & 2) !== 0,
  };
}
