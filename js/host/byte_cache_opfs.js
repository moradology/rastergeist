const DIR = "rastergeist-byte-cache-v1";

function fileOps(dir) {
  async function read(segmentId, position, length) {
    const handle = await dir.getFileHandle(segmentId);
    const file = await handle.getFile();
    return new Uint8Array(await file.slice(position, position + length).arrayBuffer());
  }

  async function remove(segmentId) {
    try { await dir.removeEntry(segmentId); }
    catch (error) { if (error.name !== "NotFoundError") throw error; }
  }
  return { read, remove };
}

/**
 * Read and remove access to segments other writers (the planner's `createWritable`, each
 * decoder's `createSyncAccessHandle`) published, for a cache whose own OPFS writer is denied.
 */
export async function openOPFSReader(storage) {
  const root = await storage.getDirectory();
  return fileOps(await root.getDirectoryHandle(DIR));
}

export async function openOPFS(storage, writerMode = "async", id = crypto.randomUUID()) {
  const root = await storage.getDirectory();
  const dir = await root.getDirectoryHandle(DIR, { create: true });
  const { read, remove } = fileOps(dir);

  async function write(segmentId, bytes) {
    const file = await dir.getFileHandle(segmentId, { create: true });
    if (writerMode === "sync") {
      const handle = await file.createSyncAccessHandle();
      try {
        for (let at = 0; at < bytes.length;) {
          const n = handle.write(bytes.subarray(at), { at });
          if (!(n > 0)) throw new Error("OPFS write stalled");
          at += n;
        }
        handle.flush();
      } finally {
        handle.close();
      }
    } else {
      const stream = await file.createWritable();
      try {
        await stream.write(bytes);
        await stream.close();
      } catch (error) {
        try { await stream.abort(); } catch {}
        throw error;
      }
    }
  }

  const scratch = "probe-" + id;
  const probe = Uint8Array.of(0, 255, 42);
  try {
    await write(scratch, probe);
    const result = await read(scratch, 0, probe.length);
    if (probe.some((byte, i) => result[i] !== byte)) throw new Error("OPFS probe failed");
  } finally {
    await remove(scratch);
  }
  return { read, write, remove };
}
