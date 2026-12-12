// Browser signals can veto an explicit opt-in or impose the throttled ceiling.
export function prefetchPolicy(mode, connection) {
  if (mode !== "off" && mode !== "auto") throw new RangeError("prefetch must be off or auto");
  const enabled = mode === "auto" && !connection?.saveData && connection?.type !== "cellular" &&
    !["2g", "slow-2g"].includes(connection?.effectiveType);
  return { enabled, throttledCeiling: enabled && connection?.effectiveType === "3g" };
}

export function requesterPays(url) {
  try {
    const { searchParams } = new URL(url, "https://relative.invalid/");
    for (const [name, value] of searchParams) {
      const key = name.toLowerCase();
      if (key === "x-amz-request-payer" || key === "userproject" ||
          (key === "x-amz-signedheaders" && value.toLowerCase().split(";").includes("x-amz-request-payer"))) return true;
    }
    return false;
  } catch {
    return true;
  }
}

// Camera motion is in CSS pixels. Match the pixel grid chosen by runQuery for
// overview selection: native mobile tiers plan in CSS, screen patches in backing pixels.
export function cameraGrid(width, height, dpr, native, tier) {
  const ratio = Number.isFinite(dpr) ? Math.max(1, dpr) : 1;
  return { width: Math.round(width / ratio), height: Math.round(height / ratio),
    planningRatio: native && tier !== "desktop" ? 1 : ratio };
}

// Reader ownership can change during admission, cancellation, or receipt of a shared
// span's last useful byte. Recheck on wake so simultaneous readers see the same owner.
export class ReaderPriority {
  waiters = new Set();
  changed() {
    for (const wake of this.waiters) wake();
  }
  async read({ signal, shouldPark, transfer, read }) {
    while (!signal.aborted && shouldPark()) {
      transfer.measure = false;
      await new Promise(resolve => {
        const wake = () => {
          this.waiters.delete(wake);
          signal.removeEventListener("abort", wake);
          resolve();
        };
        this.waiters.add(wake);
        signal.addEventListener("abort", wake, { once: true });
      });
    }
    return signal.aborted ? { done: true } : read();
  }
}
