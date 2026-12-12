// Opt-in live benchmark. Start js/demo/server.mjs, then run
// node js/tests/stac_revisit_bench.mjs http://127.0.0.1:8788
// Earth Search results, GPU budgets and the set of required blocks can change.
import { chromium } from "playwright";

const origin = process.argv[2] ?? "http://127.0.0.1:8787";
const browser = await chromium.launch({
  args: process.platform === "darwin" ? ["--use-angle=metal", "--enable-gpu"] : ["--enable-unsafe-swiftshader"],
});
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const requests = [];
  page.on("request", req => {
    if (req.method() === "POST" || req.headers().range) requests.push(req.method());
  });
  const url = new URL("/stac-mosaic.html", origin);
  for (const [step, button] of [
    ["initial"], ["detail", "zoomIn"], ["return", "zoomOut"], ["detailAgain", "zoomIn"], ["returnAgain", "zoomOut"],
  ]) {
    const start = performance.now();
    if (!button) await page.goto(url.href);
    else {
      // A previous Done message can remain on screen during the camera debounce.
      // Observe the new completion even when both visits print identical text.
      await page.evaluate(() => {
        const status = document.getElementById("status");
        window.newCompletion = false;
        const observer = new MutationObserver(() => {
          if (status.textContent.startsWith("Done")) {
            window.newCompletion = true;
            observer.disconnect();
          }
        });
        observer.observe(status, { childList: true, subtree: true, characterData: true });
      });
      await page.locator("#" + button).click();
    }
    await page.waitForFunction(requireNew => {
      const error = document.getElementById("alert");
      if (!error.hidden && !error.classList.contains("info")) throw Error(error.textContent);
      return (!requireNew || window.newCompletion) && document.getElementById("status").textContent.startsWith("Done");
    }, Boolean(button), { timeout: 90000 });
    const elapsedMs = Math.round(performance.now() - start);
    const status = await page.locator("#status").textContent();
    const searches = requests.filter(method => method === "POST").length;
    console.log(JSON.stringify({ step, elapsedMs, searches, ranges: requests.length - searches, status }));
    requests.length = 0;
  }
} finally {
  await browser.close();
}
