// Serialises the headless-Chrome SwiftShader tests across `node --test` worker processes. Software
// rasterisation is CPU-bound, and mobile_webgl2_stress asserts frame-time ratios that a second
// concurrent SwiftShader instance would skew. The lock is a directory (atomic `mkdir`) holding the
// owner's pid, so a lock left behind by a crashed run is reclaimed instead of blocking forever.
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const LOCK = join(tmpdir(), "rastergeist-swiftshader.lock");

function alive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error.code === "EPERM";
  }
}

/**
 * Waits for exclusive use of the software GPU and resolves to a `release()` function. After
 * `timeoutMs` the caller proceeds unserialised (a slow neighbour must not turn into a failure).
 */
export async function acquireChromeLock({ timeoutMs = 60000 } = {}) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    try {
      await mkdir(LOCK);
      await writeFile(join(LOCK, "pid"), String(process.pid));
      let released = false;
      return async () => {
        if (released) return;
        released = true;
        await rm(LOCK, { recursive: true, force: true });
      };
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
    }
    const owner = Number(await readFile(join(LOCK, "pid"), "utf8").catch(() => ""));
    if (owner && !alive(owner)) {
      await rm(LOCK, { recursive: true, force: true });
      continue;
    }
    if (Date.now() > deadline) return async () => {};
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
}
