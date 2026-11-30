import type { OpfsFileEntry } from '../types/webcomfy';

const OPFS_SUBDIR = 'webcomfy-models';

export async function getOpfsRootDir(): Promise<FileSystemDirectoryHandle> {
  if (!navigator.storage || typeof navigator.storage.getDirectory !== 'function') {
    throw new Error('OPFS (navigator.storage.getDirectory) is not supported in this browser context.');
  }
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(OPFS_SUBDIR, { create: true });
}

export async function listOpfsFiles(): Promise<OpfsFileEntry[]> {
  try {
    const dir = await getOpfsRootDir();
    const entries: OpfsFileEntry[] = [];
    // @ts-expect-error AsyncIterable on FileSystemDirectoryHandle in modern browsers
    for await (const [name, handle] of dir.entries()) {
      if (handle.kind === 'file') {
        const file = await (handle as FileSystemFileHandle).getFile();
        entries.push({
          name,
          sizeBytes: file.size,
          lastModified: file.lastModified,
        });
      }
    }
    return entries.sort((a, b) => b.lastModified - a.lastModified);
  } catch {
    return [];
  }
}

export async function deleteOpfsFile(fileName: string): Promise<void> {
  const dir = await getOpfsRootDir();
  await dir.removeEntry(fileName);
}

export async function clearOpfsStore(): Promise<number> {
  const files = await listOpfsFiles();
  const dir = await getOpfsRootDir();
  let removed = 0;
  for (const f of files) {
    try {
      await dir.removeEntry(f.name);
      removed += 1;
    } catch {
      // Ignore concurrent deletion errors
    }
  }
  return removed;
}

export async function writeBytesToOpfsAsync(
  fileName: string,
  bytes: Uint8Array,
  chunkSizeBytes = 16 * 1024 * 1024,
  onProgress?: (written: number, total: number) => void,
): Promise<void> {
  const dir = await getOpfsRootDir();
  const fileHandle = await dir.getFileHandle(fileName, { create: true });
  const writable = await fileHandle.createWritable();
  try {
    for (let offset = 0; offset < bytes.byteLength; offset += chunkSizeBytes) {
      const end = Math.min(offset + chunkSizeBytes, bytes.byteLength);
      const slice = bytes.subarray(offset, end);
      await writable.write(slice as unknown as BufferSource);
      onProgress?.(end, bytes.byteLength);
    }
  } finally {
    await writable.close();
  }
}

/**
 * Streams a local File (from drag & drop or file picker) directly into OPFS in bounded chunks
 * to avoid doubling mobile JS heap usage.
 */
export async function importLocalFileToOpfs(
  file: File,
  targetName?: string,
  chunkSizeBytes = 16 * 1024 * 1024,
  onProgress?: (written: number, total: number) => void,
): Promise<OpfsFileEntry> {
  const dir = await getOpfsRootDir();
  const safeName = (targetName || file.name).replace(/[/\\]/g, '_');
  const fileHandle = await dir.getFileHandle(safeName, { create: true });
  const writable = await fileHandle.createWritable();
  try {
    let offset = 0;
    while (offset < file.size) {
      const end = Math.min(offset + chunkSizeBytes, file.size);
      const blobSlice = file.slice(offset, end);
      const buf = await blobSlice.arrayBuffer();
      await writable.write(new Uint8Array(buf));
      offset = end;
      onProgress?.(offset, file.size);
    }
  } finally {
    await writable.close();
  }
  const stored = await fileHandle.getFile();
  return {
    name: safeName,
    sizeBytes: stored.size,
    lastModified: stored.lastModified,
  };
}

/**
 * Streams a remote URL (e.g. Hugging Face Hub CORS shard) straight into OPFS via ReadableStream
 * without ever buffering the entire model in JS heap RAM.
 */
export async function downloadUrlToOpfs(
  url: string,
  fileName: string,
  onProgress?: (loadedBytes: number, totalBytes: number | null) => void,
): Promise<OpfsFileEntry> {
  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} downloading ${url}`);
  }
  const contentLengthHeader = res.headers.get('content-length');
  const totalBytes = contentLengthHeader ? Number(contentLengthHeader) : null;

  const dir = await getOpfsRootDir();
  const fileHandle = await dir.getFileHandle(fileName, { create: true });
  const writable = await fileHandle.createWritable();
  let loaded = 0;

  try {
    if (res.body) {
      const reader = res.body.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          await writable.write(value as unknown as BufferSource);
          loaded += value.byteLength;
          onProgress?.(loaded, totalBytes);
        }
      }
    } else {
      const buf = new Uint8Array(await res.arrayBuffer());
      await writable.write(buf);
      loaded = buf.byteLength;
      onProgress?.(loaded, buf.byteLength);
    }
  } finally {
    await writable.close();
  }

  const stored = await fileHandle.getFile();
  return {
    name: fileName,
    sizeBytes: stored.size,
    lastModified: stored.lastModified,
  };
}

export async function readOpfsFileAsUint8Array(fileName: string): Promise<Uint8Array> {
  const dir = await getOpfsRootDir();
  const fileHandle = await dir.getFileHandle(fileName, { create: false });
  const file = await fileHandle.getFile();
  return new Uint8Array(await file.arrayBuffer());
}

export async function opfsFileExists(fileName: string): Promise<boolean> {
  try {
    const dir = await getOpfsRootDir();
    await dir.getFileHandle(fileName, { create: false });
    return true;
  } catch {
    return false;
  }
}

/**
 * Dedicated-Worker-only zero-GC chunked OPFS read using FileSystemSyncAccessHandle.
 * Falls back transparently to async Blob.arrayBuffer() if SyncAccessHandle is unavailable.
 */
export async function readOpfsFileInWorker(
  fileName: string,
  chunkSizeBytes = 16 * 1024 * 1024,
): Promise<{ data: Uint8Array; usedSyncHandle: boolean; readMs: number }> {
  const t0 = performance.now();
  const dir = await getOpfsRootDir();
  const fileHandle = await dir.getFileHandle(fileName, { create: false });

  type SyncHandleCapable = FileSystemFileHandle & {
    createSyncAccessHandle?: () => Promise<{
      getSize(): number;
      read(buffer: ArrayBufferView, options?: { at?: number }): number;
      write(buffer: ArrayBufferView, options?: { at?: number }): number;
      flush(): void;
      truncate(newSize: number): void;
      close(): void;
    }>;
  };

  const capable = fileHandle as SyncHandleCapable;
  if (typeof capable.createSyncAccessHandle === 'function') {
    const syncHandle = await capable.createSyncAccessHandle();
    try {
      const size = syncHandle.getSize();
      const out = new Uint8Array(size);
      for (let offset = 0; offset < size; offset += chunkSizeBytes) {
        const len = Math.min(chunkSizeBytes, size - offset);
        syncHandle.read(out.subarray(offset, offset + len), { at: offset });
      }
      return { data: out, usedSyncHandle: true, readMs: performance.now() - t0 };
    } finally {
      syncHandle.close();
    }
  }

  const file = await fileHandle.getFile();
  const data = new Uint8Array(await file.arrayBuffer());
  return { data, usedSyncHandle: false, readMs: performance.now() - t0 };
}

/**
 * Dedicated-Worker-only chunked OPFS write using FileSystemSyncAccessHandle.
 */
export async function writeOpfsFileInWorker(
  fileName: string,
  bytes: Uint8Array,
  chunkSizeBytes = 16 * 1024 * 1024,
): Promise<{ usedSyncHandle: boolean; writeMs: number }> {
  const t0 = performance.now();
  const dir = await getOpfsRootDir();
  const fileHandle = await dir.getFileHandle(fileName, { create: true });

  type SyncHandleCapable = FileSystemFileHandle & {
    createSyncAccessHandle?: () => Promise<{
      getSize(): number;
      write(buffer: ArrayBufferView, options?: { at?: number }): number;
      flush(): void;
      truncate(newSize: number): void;
      close(): void;
    }>;
  };

  const capable = fileHandle as SyncHandleCapable;
  if (typeof capable.createSyncAccessHandle === 'function') {
    const syncHandle = await capable.createSyncAccessHandle();
    try {
      syncHandle.truncate(0);
      for (let offset = 0; offset < bytes.byteLength; offset += chunkSizeBytes) {
        const len = Math.min(chunkSizeBytes, bytes.byteLength - offset);
        syncHandle.write(bytes.subarray(offset, offset + len), { at: offset });
      }
      syncHandle.flush();
      return { usedSyncHandle: true, writeMs: performance.now() - t0 };
    } finally {
      syncHandle.close();
    }
  }

  await writeBytesToOpfsAsync(fileName, bytes, chunkSizeBytes);
  return { usedSyncHandle: false, writeMs: performance.now() - t0 };
}
