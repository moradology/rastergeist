// Fault-injecting wrapper around the shipped worker (dist/host/worker.js). The patch module
// evaluates first (static imports run in order), then the unmodified worker.
//   ?fault=link-after-ready  every program link fails once the capability probe has reported
//                            `ready`: the renderer's first post-probe link must fall back, visibly.
//   ?fault=gpu-expr-probe    the GPU raw-input expression probe fails to compile: expressions must
//                            evaluate on the CPU while the native paged display stays on.
import "./fault_patch.js";
import "/host/worker.js";
