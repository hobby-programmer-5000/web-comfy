import type { HardwareProfile } from '../types/webcomfy';

async function probeOpfsInWorker(): Promise<{
  supported: boolean;
  syncAccessHandleSupported: boolean;
  writeMBps: number | null;
  readMBps: number | null;
}> {
  return new Promise((resolve) => {
    try {
      const worker = new Worker(new URL('./workers/opfsProbeWorker.ts', import.meta.url), {
        type: 'module',
      });
      const timer = window.setTimeout(() => {
        worker.terminate();
        resolve({
          supported: Boolean(navigator.storage?.getDirectory),
          syncAccessHandleSupported: false,
          writeMBps: null,
          readMBps: null,
        });
      }, 4000);

      worker.onmessage = (ev) => {
        window.clearTimeout(timer);
        worker.terminate();
        resolve(ev.data);
      };
      worker.onerror = () => {
        window.clearTimeout(timer);
        worker.terminate();
        resolve({
          supported: Boolean(navigator.storage?.getDirectory),
          syncAccessHandleSupported: false,
          writeMBps: null,
          readMBps: null,
        });
      };
      worker.postMessage({ ping: true });
    } catch {
      resolve({
        supported: Boolean(navigator.storage?.getDirectory),
        syncAccessHandleSupported: false,
        writeMBps: null,
        readMBps: null,
      });
    }
  });
}

export async function probeHardwareProfile(): Promise<HardwareProfile> {
  const ua = navigator.userAgent || '';
  const isIOS = /iPad|iPhone|iPod/i.test(ua) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const isAndroid = /Android/i.test(ua);
  const isMobile = isIOS || isAndroid || /Mobile/i.test(ua);
  const isSafari = /^((?!chrome|android).)*safari/i.test(ua);

  const platformLabel = isIOS
    ? 'iOS / iPadOS (Safari Metal)'
    : isAndroid
      ? 'Android (Chrome Vulkan/Dawn)'
      : isSafari
        ? 'macOS Safari (Metal)'
        : 'Desktop Browser (Chromium/WebGPU)';

  const navAny = navigator as Navigator & { deviceMemory?: number };
  const deviceMemoryGB = typeof navAny.deviceMemory === 'number' ? navAny.deviceMemory : null;
  const hardwareConcurrency = navigator.hardwareConcurrency || 4;
  const hasMeasureUAMemory =
    typeof (performance as Performance & { measureUserAgentSpecificMemory?: unknown })
      .measureUserAgentSpecificMemory === 'function';

  let quotaBytes: number | null = null;
  let usageBytes: number | null = null;
  if (navigator.storage?.estimate) {
    try {
      const est = await navigator.storage.estimate();
      quotaBytes = typeof est.quota === 'number' ? est.quota : null;
      usageBytes = typeof est.usage === 'number' ? est.usage : null;
    } catch {
      // Ignore storage estimate failure
    }
  }

  const opfsProbe = await probeOpfsInWorker();

  const adapterInfo = {
    vendor: 'unavailable',
    architecture: 'unavailable',
    device: 'unavailable',
    description: 'WebGPU adapter not available',
  };
  const features = {
    shaderF16: false,
    subgroups: false,
    subgroupsF16: false,
    timestampQuery: false,
  };
  const limits = {
    maxBufferSize: 0,
    maxStorageBufferBindingSize: 0,
    maxComputeWorkgroupStorageSize: 0,
    maxComputeInvocationsPerWorkgroup: 0,
    maxComputeWorkgroupSizeX: 0,
  };

  let hasWebGPU = false;
  if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter) {
        hasWebGPU = true;
        const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
        if (info) {
          adapterInfo.vendor = info.vendor || 'unknown';
          adapterInfo.architecture = info.architecture || 'unknown';
          adapterInfo.device = info.device || 'unknown';
          adapterInfo.description = info.description || `${info.vendor || ''} ${info.architecture || ''}`.trim() || 'WebGPU GPU';
        } else {
          adapterInfo.description = 'WebGPU Adapter Ready';
        }

        const featSet = adapter.features as ReadonlySet<string>;
        features.shaderF16 = featSet.has('shader-f16');
        features.subgroups = featSet.has('subgroups');
        features.subgroupsF16 = featSet.has('subgroups-f16');
        features.timestampQuery = featSet.has('timestamp-query');

        limits.maxBufferSize = adapter.limits.maxBufferSize;
        limits.maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
        limits.maxComputeWorkgroupStorageSize = adapter.limits.maxComputeWorkgroupStorageSize;
        limits.maxComputeInvocationsPerWorkgroup = adapter.limits.maxComputeInvocationsPerWorkgroup;
        limits.maxComputeWorkgroupSizeX = adapter.limits.maxComputeWorkgroupSizeX;
      }
    } catch {
      hasWebGPU = false;
    }
  }

  const maxBindingMB = limits.maxStorageBufferBindingSize > 0
    ? Math.floor(limits.maxStorageBufferBindingSize / (1024 * 1024))
    : 128;

  // Conservative mobile shard ceiling staying well below 256MB baseline & iOS Jetsam ActiveHard 2048MB
  const safeChunkMB = isMobile
    ? Math.max(16, Math.min(64, Math.floor(maxBindingMB / 2)))
    : Math.max(32, Math.min(128, Math.floor(maxBindingMB / 2)));

  const recommendedStagePeakMB = isIOS
    ? 850
    : isAndroid
      ? deviceMemoryGB && deviceMemoryGB <= 6
        ? 700
        : 1024
      : 2048;

  const riskTier: HardwareProfile['mobileBudget']['riskTier'] = isIOS || (isAndroid && (deviceMemoryGB ?? 8) <= 8)
    ? 'tight-mobile'
    : isMobile
      ? 'moderate'
      : 'low';

  const summary = !hasWebGPU
    ? 'WebGPU 어댑터를 감지하지 못했습니다. HTTPS 환경 및 브라우저 WebGPU 활성 상태를 확인하세요 (WASM 폴백 동작).'
    : isIOS
      ? `iOS Safari Metal WebGPU 감지됨. Jetsam(ActiveHard ~2GB) 회피를 위해 스테이지당 <${recommendedStagePeakMB}MB 및 Policy C(일회용 Worker + OPFS ${safeChunkMB}MB 청크)를 강제 권장합니다.`
      : isAndroid
        ? `Android Chrome Vulkan WebGPU 감지됨. maxStorageBufferBindingSize=${maxBindingMB}MB 기준 ${safeChunkMB}MB 청크 분할 + Policy C 스테이지 격리를 권장합니다.`
        : `데스크톱 WebGPU 감지됨(maxBinding ${maxBindingMB}MB). 모바일 시뮬레이션 청크(${safeChunkMB}MB) 및 Policy A/B/C 누수 대조 실험에 적합합니다.`;

  return {
    hasWebGPU,
    userAgent: ua,
    platformLabel,
    isMobile,
    isIOS,
    isAndroid,
    isSafari,
    crossOriginIsolated: Boolean(window.crossOriginIsolated),
    hasMeasureUAMemory,
    deviceMemoryGB,
    hardwareConcurrency,
    adapterInfo,
    features,
    limits,
    opfs: {
      supported: opfsProbe.supported,
      syncAccessHandleSupported: opfsProbe.syncAccessHandleSupported,
      quotaBytes,
      usageBytes,
      writeMBps: opfsProbe.writeMBps,
      readMBps: opfsProbe.readMBps,
    },
    mobileBudget: {
      safeChunkMB,
      recommendedStagePeakMB,
      riskTier,
      summary,
    },
  };
}
