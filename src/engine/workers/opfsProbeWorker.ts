/// <reference lib="webworker" />

self.onmessage = async () => {
  try {
    if (!navigator.storage || typeof navigator.storage.getDirectory !== 'function') {
      self.postMessage({ supported: false, syncAccessHandleSupported: false, writeMBps: null, readMBps: null });
      return;
    }
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle('webcomfy-models', { create: true });
    const handle = await dir.getFileHandle('__probe_io__.bin', { create: true });

    type SyncCapable = FileSystemFileHandle & {
      createSyncAccessHandle?: () => Promise<{
        write(buf: ArrayBufferView, opts?: { at?: number }): number;
        read(buf: ArrayBufferView, opts?: { at?: number }): number;
        flush(): void;
        truncate(size: number): void;
        close(): void;
      }>;
    };

    const syncCapable = handle as SyncCapable;
    if (typeof syncCapable.createSyncAccessHandle !== 'function') {
      await dir.removeEntry('__probe_io__.bin').catch(() => {});
      self.postMessage({ supported: true, syncAccessHandleSupported: false, writeMBps: null, readMBps: null });
      return;
    }

    const probeMB = 8;
    const payload = new Uint8Array(probeMB * 1024 * 1024);
    for (let i = 0; i < payload.length; i += 4096) {
      payload[i] = (i >> 12) & 0xff;
    }
    const readBuf = new Uint8Array(payload.length);

    const sync = await syncCapable.createSyncAccessHandle();
    try {
      sync.truncate(0);
      const w0 = performance.now();
      sync.write(payload, { at: 0 });
      sync.flush();
      const wMs = Math.max(0.1, performance.now() - w0);

      const r0 = performance.now();
      sync.read(readBuf, { at: 0 });
      const rMs = Math.max(0.1, performance.now() - r0);

      const writeMBps = Number((probeMB / (wMs / 1000)).toFixed(1));
      const readMBps = Number((probeMB / (rMs / 1000)).toFixed(1));

      self.postMessage({
        supported: true,
        syncAccessHandleSupported: true,
        writeMBps,
        readMBps,
      });
    } finally {
      sync.close();
      await dir.removeEntry('__probe_io__.bin').catch(() => {});
    }
  } catch (err) {
    self.postMessage({
      supported: false,
      syncAccessHandleSupported: false,
      writeMBps: null,
      readMBps: null,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
