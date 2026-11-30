import type { VramTelemetrySample } from '../types/webcomfy';

export interface TrackedResource {
  kind: 'buffer' | 'texture';
  sizeBytes: number;
  label: string;
  createdAtMs: number;
}

export interface VramSnapshot {
  activeBytes: number;
  peakBytes: number;
  activeMB: number;
  peakMB: number;
  bufferCount: number;
  textureCount: number;
  totalAllocations: number;
  totalDestroys: number;
  deviceDestroyed: boolean;
}

export interface VramLedger {
  recordCreate(resource: object, kind: 'buffer' | 'texture', sizeBytes: number, label: string): void;
  recordDestroy(resource: object): void;
  recordDeviceDestroy(): void;
  resetPeak(): void;
  getSnapshot(): VramSnapshot;
  makeSample(tMs: number, stageId: string, event: string, jsHeapMB: number | null, isPostRelease?: boolean): VramTelemetrySample;
}

const BYTES_PER_PIXEL: Record<string, number> = {
  r8unorm: 1,
  r8snorm: 1,
  r8uint: 1,
  r8sint: 1,
  r16uint: 2,
  r16sint: 2,
  r16float: 2,
  rg8unorm: 2,
  rg8snorm: 2,
  rg8uint: 2,
  rg8sint: 2,
  r32uint: 4,
  r32sint: 4,
  r32float: 4,
  rg16uint: 4,
  rg16sint: 4,
  rg16float: 4,
  rgba8unorm: 4,
  'rgba8unorm-srgb': 4,
  rgba8snorm: 4,
  rgba8uint: 4,
  rgba8sint: 4,
  bgra8unorm: 4,
  'bgra8unorm-srgb': 4,
  rg32uint: 8,
  rg32sint: 8,
  rg32float: 8,
  rgba16uint: 8,
  rgba16sint: 8,
  rgba16float: 8,
  rgba32uint: 16,
  rgba32sint: 16,
  rgba32float: 16,
};

export function estimateTextureBytes(desc: GPUTextureDescriptor): number {
  let width = 1;
  let height = 1;
  let depth = 1;
  if (Array.isArray(desc.size)) {
    width = desc.size[0] ?? 1;
    height = desc.size[1] ?? 1;
    depth = desc.size[2] ?? 1;
  } else {
    const ext = desc.size as GPUExtent3DDict;
    width = ext.width ?? 1;
    height = ext.height ?? 1;
    depth = ext.depthOrArrayLayers ?? 1;
  }
  const bpp = BYTES_PER_PIXEL[desc.format] ?? 4;
  const mipFactor = desc.mipLevelCount && desc.mipLevelCount > 1 ? 1.333 : 1;
  return Math.round(width * height * depth * bpp * mipFactor);
}

export function createVramLedger(): VramLedger {
  const active = new Map<object, TrackedResource>();
  let activeBytes = 0;
  let peakBytes = 0;
  let bufferCount = 0;
  let textureCount = 0;
  let totalAllocations = 0;
  let totalDestroys = 0;
  let deviceDestroyed = false;

  return {
    recordCreate(resource, kind, sizeBytes, label) {
      if (active.has(resource)) return;
      const safeSize = Math.max(0, Number.isFinite(sizeBytes) ? sizeBytes : 0);
      active.set(resource, {
        kind,
        sizeBytes: safeSize,
        label: label || `unnamed-${kind}`,
        createdAtMs: performance.now(),
      });
      activeBytes += safeSize;
      if (activeBytes > peakBytes) {
        peakBytes = activeBytes;
      }
      if (kind === 'buffer') bufferCount += 1;
      else textureCount += 1;
      totalAllocations += 1;
    },

    recordDestroy(resource) {
      const entry = active.get(resource);
      if (!entry) return;
      active.delete(resource);
      activeBytes = Math.max(0, activeBytes - entry.sizeBytes);
      if (entry.kind === 'buffer') bufferCount = Math.max(0, bufferCount - 1);
      else textureCount = Math.max(0, textureCount - 1);
      totalDestroys += 1;
    },

    recordDeviceDestroy() {
      deviceDestroyed = true;
      totalDestroys += active.size;
      active.clear();
      activeBytes = 0;
      bufferCount = 0;
      textureCount = 0;
    },

    resetPeak() {
      peakBytes = activeBytes;
    },

    getSnapshot(): VramSnapshot {
      const toMB = (b: number) => Number((b / (1024 * 1024)).toFixed(2));
      return {
        activeBytes,
        peakBytes,
        activeMB: toMB(activeBytes),
        peakMB: toMB(peakBytes),
        bufferCount,
        textureCount,
        totalAllocations,
        totalDestroys,
        deviceDestroyed,
      };
    },

    makeSample(tMs, stageId, event, jsHeapMB, isPostRelease = false): VramTelemetrySample {
      const snap = this.getSnapshot();
      return {
        tMs: Number(tMs.toFixed(1)),
        stageId,
        event,
        activeGpuMB: snap.activeMB,
        peakGpuMB: snap.peakMB,
        unreleasedGpuMB: isPostRelease ? snap.activeMB : 0,
        jsHeapMB: jsHeapMB === null ? null : Number(jsHeapMB.toFixed(2)),
        bufferCount: snap.bufferCount + snap.textureCount,
      };
    },
  };
}

/**
 * Instruments a GPUDevice in-place by wrapping createBuffer, createTexture, and destroy.
 * Safe to call multiple times on the same device (idempotent via WeakSet).
 */
const instrumentedDevices = new WeakSet<object>();

export function instrumentGpuDevice(device: GPUDevice, ledger: VramLedger): GPUDevice {
  if (instrumentedDevices.has(device)) {
    return device;
  }
  instrumentedDevices.add(device);

  const origCreateBuffer = device.createBuffer.bind(device);
  const origCreateTexture = device.createTexture.bind(device);
  const origDestroy = device.destroy.bind(device);

  device.createBuffer = function patchedCreateBuffer(descriptor: GPUBufferDescriptor): GPUBuffer {
    const buffer = origCreateBuffer(descriptor);
    ledger.recordCreate(buffer, 'buffer', descriptor.size, descriptor.label ?? 'gpu-buffer');

    const origBufDestroy = buffer.destroy.bind(buffer);
    buffer.destroy = function patchedBufDestroy(): undefined {
      ledger.recordDestroy(buffer);
      origBufDestroy();
      return undefined;
    };

    return buffer;
  };

  device.createTexture = function patchedCreateTexture(descriptor: GPUTextureDescriptor): GPUTexture {
    const texture = origCreateTexture(descriptor);
    ledger.recordCreate(texture, 'texture', estimateTextureBytes(descriptor), descriptor.label ?? 'gpu-texture');

    const origTexDestroy = texture.destroy.bind(texture);
    texture.destroy = function patchedTexDestroy(): undefined {
      ledger.recordDestroy(texture);
      origTexDestroy();
      return undefined;
    };

    return texture;
  };

  device.destroy = function patchedDeviceDestroy(): undefined {
    ledger.recordDeviceDestroy();
    origDestroy();
    return undefined;
  };

  return device;
}

/**
 * Installs prototype-level WebGPU interception inside a Dedicated Worker so even Emscripten /
 * emdawnwebgpu internal GPUDevice allocations made by onnxruntime-web are accurately metered.
 */
let globalWebGpuPatched = false;
const trackedWorkerDevices = new Set<GPUDevice>();
let strippedAdapterFeatures = new Set<string>();

/**
 * Configures optional WebGPU features (e.g. 'subgroups', 'shader-f16') to strip from
 * GPUAdapter.prototype.requestDevice() inside this Worker so onnxruntime-web keeps its own
 * native emdawnwebgpu wgpu::Instance lifecycle while avoiding buggy mobile GPU shader paths
 * (such as Qualcomm Adreno-7xx subgroup / f16 MatMulNBits silent numerical corruption).
 */
export function setWorkerGpuFeatureStripList(features: string[]): void {
  strippedAdapterFeatures = new Set(features);
}

export function installGlobalWebGpuVramInterceptor(ledger: VramLedger): void {
  if (globalWebGpuPatched) return;
  if (typeof GPUDevice === 'undefined' || typeof GPUBuffer === 'undefined') return;
  globalWebGpuPatched = true;

  if (typeof GPUAdapter !== 'undefined' && GPUAdapter.prototype.requestDevice) {
    const origRequestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = function patchedRequestDevice(
      descriptor?: GPUDeviceDescriptor,
    ): Promise<GPUDevice> {
      if (strippedAdapterFeatures.size === 0 || !descriptor?.requiredFeatures) {
        return origRequestDevice.call(this, descriptor);
      }
      const filtered = Array.from(descriptor.requiredFeatures).filter(
        (feat) => !strippedAdapterFeatures.has(String(feat)),
      );
      return origRequestDevice.call(this, {
        ...descriptor,
        requiredFeatures: filtered,
      });
    };
  }

  const origDevCreateBuffer = GPUDevice.prototype.createBuffer;
  const origDevCreateTexture = GPUDevice.prototype.createTexture;
  const origDevDestroy = GPUDevice.prototype.destroy;
  const origBufDestroy = GPUBuffer.prototype.destroy;
  const origTexDestroy = typeof GPUTexture !== 'undefined' ? GPUTexture.prototype.destroy : null;

  GPUDevice.prototype.createBuffer = function patchedProtoCreateBuffer(descriptor: GPUBufferDescriptor): GPUBuffer {
    trackedWorkerDevices.add(this);
    const buf = origDevCreateBuffer.call(this, descriptor);
    ledger.recordCreate(buf, 'buffer', descriptor.size, descriptor.label ?? 'ort-gpu-buffer');
    return buf;
  };

  GPUBuffer.prototype.destroy = function patchedProtoBufDestroy(): undefined {
    ledger.recordDestroy(this);
    return origBufDestroy.call(this);
  };

  GPUDevice.prototype.createTexture = function patchedProtoCreateTexture(descriptor: GPUTextureDescriptor): GPUTexture {
    trackedWorkerDevices.add(this);
    const tex = origDevCreateTexture.call(this, descriptor);
    ledger.recordCreate(tex, 'texture', estimateTextureBytes(descriptor), descriptor.label ?? 'ort-gpu-texture');
    return tex;
  };

  if (origTexDestroy && typeof GPUTexture !== 'undefined') {
    GPUTexture.prototype.destroy = function patchedProtoTexDestroy(): undefined {
      ledger.recordDestroy(this);
      return origTexDestroy.call(this);
    };
  }

  GPUDevice.prototype.destroy = function patchedProtoDevDestroy(): undefined {
    trackedWorkerDevices.delete(this);
    ledger.recordDeviceDestroy();
    return origDevDestroy.call(this);
  };
}

export function destroyAllTrackedWorkerGpuDevices(): void {
  for (const dev of Array.from(trackedWorkerDevices)) {
    try {
      dev.destroy();
    } catch {
      // Ignore already-destroyed devices
    }
  }
  trackedWorkerDevices.clear();
}

/**
 * Reads JS heap usage when exposed by Chromium (window.performance.memory).
 * Note: Safari/WebKit intentionally omits this non-standard API and returns null.
 */
export function readJsHeapMB(): number | null {
  const perf = performance as Performance & {
    memory?: { usedJSHeapSize?: number };
  };
  if (perf.memory && typeof perf.memory.usedJSHeapSize === 'number') {
    return Number((perf.memory.usedJSHeapSize / (1024 * 1024)).toFixed(2));
  }
  return null;
}
