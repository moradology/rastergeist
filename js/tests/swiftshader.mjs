import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { glob, mkdtemp, rm } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { acquireChromeLock } from "./chrome_lock.mjs";

async function findChrome() {
  const shells = process.platform === "darwin" ? await Array.fromAsync(glob(join(homedir(),
    "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-*/chrome-headless-shell"))) : [];
  return process.env.CHROME_BIN ?? [...shells.sort().reverse(), "/usr/bin/google-chrome", "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
}

// Run `page` (a file) in headless Chrome on SwiftShader and return the JSON it logs after `tag`.
export async function runInChrome(t, chrome, dir, page, tag) {
  const processFlags = process.platform === "darwin" ? ["--no-zygote", "--single-process", "--in-process-gpu"] : [];
  const browser = spawn(chrome, ["--headless", "--no-sandbox", ...processFlags, "--disable-gpu-compositing", "--use-gl=angle",
    "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--allow-file-access-from-files", "--enable-logging=stderr",
    "--disable-background-networking", "--disable-dev-shm-usage", "--user-data-dir=" + join(dir, "profile"),
    pathToFileURL(page).href], { stdio: ["ignore", "ignore", "pipe"] });
  const closed = new Promise((resolve) => browser.once("close", resolve));
  t.after(async () => { browser.kill(); await closed; });
  const pattern = new RegExp(tag + " (\\{.*\\})\", source:");
  for await (const line of createInterface({ input: browser.stderr })) {
    const match = line.match(pattern);
    if (match) return JSON.parse(match[1]);
  }
  return null;
}

export async function sandbox(t) {
  const chrome = await findChrome();
  if (!chrome) return null;
  const release = await acquireChromeLock();
  const dir = await mkdtemp(join(tmpdir(), "rg-paged-"));
  t.after(async () => {
    await rm(dir, { recursive: true, force: true, maxRetries: 4 });
    await release();
  });
  return { chrome, dir };
}
