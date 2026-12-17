// Canonical cross-browser smoke cases and what a correct engine must report for each. Shared by
// the smoke page (smoke.js, served at /__rg_test__/cases.js) and the result gate
// (js/tests/playwright_launcher.mjs), which checks every submitted record's `expect` against it
// and never trusts the record's own value.
//   "native"           status native-pass, renderer webgl2, pagedNative true (when native is required)
//   "fallback"         a deliberately injected fault; the worker must *report* fallback-pass
//   "native-cpu-expr"  native display with the GPU expression path disabled by a probe fault
export const CASE_EXPECTATIONS = Object.freeze({
  "worker-scalar": "native",
  "worker-rgb": "native",
  "worker-mosaic": "native",
  "maplibre-host-gl": "native",
  "fault-link-after-probe": "fallback",
  "fault-gpu-expr-probe": "native-cpu-expr",
});

/** Injected cases whose wrapper must report a nonzero `faultInjected` count. */
export const FAULT_CASES = Object.freeze(["fault-link-after-probe", "fault-gpu-expr-probe"]);

/** Text the injected post-probe link failure puts in the program info log (fault_patch.js). */
export const LINK_FAULT = "rg-fault: injected post-probe link failure";
