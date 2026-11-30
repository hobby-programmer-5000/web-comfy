import type {
  DagNodeId,
  DagNodeStatus,
  DagRunConfig,
  DagRunSummary,
  MemoryPolicy,
  PolicyBenchmarkConfig,
  PolicyBenchmarkReport,
  StageMetric,
  VramTelemetrySample,
} from '../types/webcomfy';
import { listOpfsFiles } from './opfsStore';
import { readJsHeapMB } from './vramProxy';

function sampleBrowserMemoryMB(): number | null {
  // Note: performance.measureUserAgentSpecificMemory() intentionally delays up to 20-60s
  // per W3C side-channel mitigation spec, which would distort E2E stage latency.
  // Use instant synchronous Chromium performance.memory when exposed.
  return readJsHeapMB();
}

export const POLICY_LABELS: Record<MemoryPolicy, string> = {
  A: 'Policy A — Naive Shared Device (session.release() only)',
  B: 'Policy B — Persistent Worker + Explicit device.destroy()',
  C: 'Policy C — Ephemeral Stage Worker + OPFS Streaming + worker.terminate()',
};

export const DAG_TOPOLOGICAL_ORDER: DagNodeId[] = [
  'slm_director',
  'clip_encode',
  'ksampler_denoiser',
  'vae_decode',
];

export function hashCacheKey(parts: Array<string | number | boolean>): string {
  const joined = parts.map(String).join('|');
  let h = 2166136261 >>> 0;
  for (let i = 0; i < joined.length; i++) {
    h ^= joined.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

export function computeDagCacheKeys(cfg: DagRunConfig): Record<DagNodeId, string> {
  const slmKey = hashCacheKey(['slm', cfg.enableSlmDirector, cfg.slmModelId, cfg.prompt.trim()]);
  const clipKey = hashCacheKey(['clip', slmKey, cfg.diffusionBackbone, cfg.negativePrompt.trim()]);
  const unetKey = hashCacheKey(['unet', clipKey, cfg.diffusionBackbone, cfg.steps, cfg.seed, cfg.resolution]);
  const vaeKey = hashCacheKey(['vae', unetKey, cfg.vaeMode, cfg.tileSize, cfg.tileOverlap]);
  return {
    slm_director: slmKey,
    clip_encode: clipKey,
    ksampler_denoiser: unetKey,
    vae_decode: vaeKey,
  };
}

function sleep(ms: number): Promise<void> {
  return ms > 0 ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve();
}

function createStageWorker(): Worker {
  return new Worker(new URL('./workers/stageWorker.ts', import.meta.url), {
    type: 'module',
  });
}

function callWorker<T>(
  worker: Worker,
  message: Record<string, unknown>,
  transfer: Transferable[] = [],
  onProgress?: (detail: string) => void,
): Promise<T> {
  const id = Math.random().toString(36).slice(2);
  return new Promise((resolve, reject) => {
    const onMessage = (ev: MessageEvent) => {
      const data = ev.data;
      if (data?.type === 'PROGRESS') {
        onProgress?.(data.detail);
        return;
      }
      if (data?.id !== id) return;
      worker.removeEventListener('message', onMessage);
      worker.removeEventListener('error', onError);
      if (data.type === 'ERROR') {
        reject(new Error(data.error || 'Worker stage error'));
      } else {
        resolve(data.payload as T);
      }
    };
    const onError = (err: ErrorEvent) => {
      worker.removeEventListener('message', onMessage);
      worker.removeEventListener('error', onError);
      reject(new Error(err.message || 'Unhandled worker crash (possible OOM)'));
    };
    worker.addEventListener('message', onMessage);
    worker.addEventListener('error', onError);
    worker.postMessage({ ...message, id }, transfer);
  });
}

const DEFAULT_STAGE_NAMES = ['SLM Encoder', 'CLIP Text', 'UNet Denoiser', 'VAE Decoder', 'ControlNet', 'Upscaler'];

/**
 * Runs a real onnxruntime-web WebGPU multi-stage benchmark under Policy A, B, or C.
 * Measures active/peak GPUBuffer MB, unreleased VRAM after session.release(), OPFS read time,
 * worker teardown overhead, and JS heap trajectory.
 */
export async function runPolicyBenchmark(
  policy: MemoryPolicy,
  config: PolicyBenchmarkConfig,
  onProgress?: (statusText: string, partialTimeline: VramTelemetrySample[]) => void,
): Promise<PolicyBenchmarkReport> {
  const baseUrl = new URL('./', window.location.href).href;
  const runOriginMs = performance.timeOrigin + performance.now();
  const wallStart = performance.now();
  const stages: StageMetric[] = [];
  const timeline: VramTelemetrySample[] = [];
  let backendUsed: 'webgpu' | 'wasm' = 'webgpu';
  let oomOccurred = false;
  let errorMessage: string | undefined;

  let persistentWorker: Worker | null = policy === 'C' ? null : createStageWorker();

  try {
    for (let iter = 0; iter < config.iterations; iter++) {
      for (let s = 0; s < config.stagesCount; s++) {
        const stageId = `iter${iter + 1}_s${s + 1}`;
        const baseName = DEFAULT_STAGE_NAMES[s % DEFAULT_STAGE_NAMES.length];
        const stageName = config.iterations > 1 ? `Run ${iter + 1} · ${baseName}` : baseName;

        onProgress?.(
          `[${POLICY_LABELS[policy].split('—')[0].trim()}] Executing ${stageName} (${config.weightMBPerStage}MB shard)...`,
          [...timeline],
        );

        const worker = policy === 'C' ? createStageWorker() : persistentWorker!;
        const spawnT0 = performance.now();

        const res = await callWorker<{
          metric: StageMetric;
          timeline: VramTelemetrySample[];
          backendUsed: 'webgpu' | 'wasm';
        }>(worker, {
          type: 'RUN_SYNTHETIC_STAGE',
          baseUrl,
          stageId,
          stageName,
          weightMB: config.weightMBPerStage,
          chunkSizeMB: config.chunkSizeMB,
          policy,
          keepAnchorSessionInPolicyA: config.keepAnchorSessionInPolicyA,
          runOriginMs,
        });

        backendUsed = res.backendUsed;
        const mainHeapNow = readJsHeapMB();
        for (const sample of res.timeline) {
          if (sample.jsHeapMB === null && mainHeapNow !== null) {
            sample.jsHeapMB = mainHeapNow;
          }
        }
        if (res.metric.jsHeapMB === null && mainHeapNow !== null) {
          res.metric.jsHeapMB = mainHeapNow;
        }
        timeline.push(...res.timeline);

        if (policy === 'C') {
          const termStart = performance.now();
          worker.terminate();
          await sleep(config.cooldownMs);
          const termMs = performance.now() - termStart;
          res.metric.teardownMs = Number((res.metric.teardownMs + termMs).toFixed(1));
          res.metric.totalMs = Number((performance.now() - spawnT0).toFixed(1));
          res.metric.afterTeardownGpuMB = 0;
          timeline.push({
            tMs: Number(Math.max(0, performance.timeOrigin + performance.now() - runOriginMs).toFixed(1)),
            stageId,
            event: 'worker-terminated',
            activeGpuMB: 0,
            peakGpuMB: res.metric.peakGpuMB,
            unreleasedGpuMB: 0,
            jsHeapMB: readJsHeapMB(),
            bufferCount: 0,
          });
        } else if (policy === 'B') {
          // Policy B tests whether a single persistent worker can rebind WebGPU after device.destroy().
          await sleep(config.cooldownMs);
        }

        stages.push(res.metric);
      }
    }
  } catch (err) {
    oomOccurred = true;
    errorMessage = err instanceof Error ? err.message : String(err);
  } finally {
    if (persistentWorker) {
      try {
        await callWorker(persistentWorker, { type: 'CLEANUP_ALL' });
      } catch {
        // Ignore cleanup failure after OOM
      }
      persistentWorker.terminate();
      persistentWorker = null;
    }
  }

  const finalBrowserMem = sampleBrowserMemoryMB();
  const peakGpuMB = stages.reduce((acc, st) => Math.max(acc, st.peakGpuMB), 0);
  const endResidualGpuMB = stages.length > 0 ? stages[stages.length - 1].afterTeardownGpuMB : 0;
  const heapSamples = timeline.map((t) => t.jsHeapMB).filter((v): v is number => v !== null);
  if (finalBrowserMem !== null) heapSamples.push(finalBrowserMem);
  const peakJsHeapMB = heapSamples.length > 0 ? Math.max(...heapSamples) : null;
  const endJsHeapMB = finalBrowserMem ?? (heapSamples.length > 0 ? heapSamples[heapSamples.length - 1] : null);

  return {
    policy,
    policyLabel: POLICY_LABELS[policy],
    config,
    backendUsed,
    peakGpuMB: Number(peakGpuMB.toFixed(2)),
    endResidualGpuMB: Number(endResidualGpuMB.toFixed(2)),
    peakJsHeapMB: peakJsHeapMB !== null ? Number(peakJsHeapMB.toFixed(2)) : null,
    endJsHeapMB: endJsHeapMB !== null ? Number(endJsHeapMB.toFixed(2)) : null,
    totalTimeMs: Number((performance.now() - wallStart).toFixed(1)),
    totalOpfsReadMs: Number(stages.reduce((acc, s) => acc + s.opfsReadMs, 0).toFixed(1)),
    totalTeardownMs: Number(stages.reduce((acc, s) => acc + s.teardownMs, 0).toFixed(1)),
    oomOccurred,
    errorMessage,
    stages,
    timeline,
    timestampIso: new Date().toISOString(),
  };
}

/**
 * In-memory DAG intermediate cache so changing only seed or VAE mode skips unchanged upstream stages.
 */
interface DagArtifactCache {
  slm?: { key: string; expandedPrompt: string; usedRealSlm: boolean };
  clip?: { key: string; embedding: ArrayBuffer; usedRealModel: boolean };
  unet?: { key: string; latent: ArrayBuffer; usedRealModel: boolean };
}

const dagCache: DagArtifactCache = {};
let detectedBrokenWebGpuMatMulNBits = false;

export function clearDagArtifactCache(): void {
  delete dagCache.slm;
  delete dagCache.clip;
  delete dagCache.unet;
}

function rgbaToDataUrl(rgba: Uint8ClampedArray, width: number, height: number): string {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL('image/png');
}

export function matchOpfsStageFiles(opfsNames: string[], prefix: string): { onnx?: string; externals: string[] } {
  // Never mistake synthetic benchmark proxy files (`bench_*`) for user-imported real ONNX models
  const realFiles = opfsNames.filter((n) => !n.toLowerCase().startsWith('bench_'));
  const onnx = realFiles.find((n) => n.toLowerCase().includes(prefix) && n.toLowerCase().endsWith('.onnx'));
  if (!onnx) return { externals: [] };
  const stem = onnx.replace(/\.onnx$/i, '');
  const externals = realFiles.filter(
    (n) => n !== onnx && (n.startsWith(stem) || n.toLowerCase().includes(`${prefix}_data`) || n.toLowerCase().includes(`${prefix}.onnx.data`)),
  );
  return { onnx, externals };
}

/**
 * Executes the 4-Node WebComfy DAG (`SLM Prompt Director -> CLIP -> 1-Step Denoiser -> TAESD/Tiled VAE`)
 * using the selected MemoryPolicy (A/B/C) and DAG upstream caching.
 */
export async function executeWebComfyDag(
  config: DagRunConfig,
  onUpdate: (nodes: DagNodeStatus[], timeline: VramTelemetrySample[]) => void,
): Promise<DagRunSummary> {
  const baseUrl = new URL('./', window.location.href).href;
  const runOriginMs = performance.timeOrigin + performance.now();
  const wallStart = performance.now();
  const keys = computeDagCacheKeys(config);
  const timeline: VramTelemetrySample[] = [];
  const opfsFiles = await listOpfsFiles();
  const opfsNames = opfsFiles.map((f) => f.name);

  const nodes: DagNodeStatus[] = [
    {
      id: 'slm_director',
      label: config.enableSlmDirector ? `SLM Prompt Director (${config.slmModelId.split('/')[1] || config.slmModelId})` : 'SLM Prompt Director (Bypass)',
      state: 'queued',
      detail: 'Waiting',
      elapsedMs: 0,
      peakGpuMB: 0,
      afterTeardownGpuMB: 0,
      cacheKey: keys.slm_director,
    },
    {
      id: 'clip_encode',
      label: 'CLIP Text Encode (77 tokens)',
      state: 'queued',
      detail: 'Waiting',
      elapsedMs: 0,
      peakGpuMB: 0,
      afterTeardownGpuMB: 0,
      cacheKey: keys.clip_encode,
    },
    {
      id: 'ksampler_denoiser',
      label: `KSampler (${config.diffusionBackbone}, ${config.steps}-step Euler)`,
      state: 'queued',
      detail: 'Waiting',
      elapsedMs: 0,
      peakGpuMB: 0,
      afterTeardownGpuMB: 0,
      cacheKey: keys.ksampler_denoiser,
    },
    {
      id: 'vae_decode',
      label: `VAE Decode (${config.vaeMode.toUpperCase()})`,
      state: 'queued',
      detail: 'Waiting',
      elapsedMs: 0,
      peakGpuMB: 0,
      afterTeardownGpuMB: 0,
      cacheKey: keys.vae_decode,
    },
  ];

  const emit = () => onUpdate(nodes.map((n) => ({ ...n })), [...timeline]);
  emit();

  let persistentWorker: Worker | null = config.policy === 'C' ? null : createStageWorker();
  let expandedPrompt = config.prompt.trim();
  let realDiffusionCount = 0;
  let usedRealSlm = false;
  let slmFallbackNote: string | null = null;
  const stageExecNotes: string[] = [];
  let tileCount = 1;
  let imageDataUrl: string | null = null;

  type DiffusionStageResult = {
    usedRealModel: boolean;
    elapsedMs: number;
    peakGpuMB: number;
    afterTeardownGpuMB: number;
    tileCount?: number;
    timeline: VramTelemetrySample[];
    outputBuffer: ArrayBuffer;
    outputWidth?: number;
    outputHeight?: number;
    executionNote?: string;
  };

  type EpTier = 'webgpu-ort-native' | 'webgpu-no-f16' | 'wasm';

  const runDiffusionStageWithFreshWorkerRecovery = async (
    nodeIndex: 1 | 2 | 3,
    stageLabel: string,
    hasRealOpfsModel: boolean,
    makePayload: (epTier: EpTier) => { payload: Record<string, unknown>; transfer: Transferable[] },
    usesMatMulNBits = false,
  ): Promise<DiffusionStageResult> => {
    // If an earlier MatMulNBits stage (CLIP) already proved this mobile GPU driver corrupts MatMulNBits on WebGPU,
    // skip wasted broken WebGPU attempts on UNet and run directly on bit-exact WASM SIMD while keeping FP32 VAE on WebGPU.
    const tiers: EpTier[] = hasRealOpfsModel
      ? usesMatMulNBits && detectedBrokenWebGpuMatMulNBits
        ? ['wasm']
        : ['webgpu-ort-native', 'webgpu-no-f16', 'wasm']
      : ['webgpu-ort-native'];
    let lastErr: unknown = null;

    for (let i = 0; i < tiers.length; i++) {
      const epTier = tiers[i];
      const useFreshWorker = config.policy === 'C' || i > 0;
      const worker = useFreshWorker ? createStageWorker() : persistentWorker!;
      try {
        if (epTier === 'webgpu-no-f16') {
          nodes[nodeIndex].detail = `${stageLabel}: 수치 왜곡/GPU 오류 감지 → 새 Worker WebGPU FP32(no-f16) 재시도...`;
          emit();
        } else if (epTier === 'wasm') {
          nodes[nodeIndex].detail = `${stageLabel}: 모바일 WebGPU MatMulNBits 우회 → 새 Worker WASM 정밀 실행 중...`;
          emit();
        }
        const { payload, transfer } = makePayload(epTier);
        const res = await callWorker<DiffusionStageResult>(worker, payload, transfer, (detail) => {
          nodes[nodeIndex].detail = detail;
          emit();
        });
        if (usesMatMulNBits && epTier === 'wasm') {
          detectedBrokenWebGpuMatMulNBits = true;
        }
        if (useFreshWorker) {
          worker.terminate();
          await sleep(config.cooldownMs);
        }
        return res;
      } catch (err) {
        lastErr = err;
        // Always terminate the worker that suffered GPU device loss or numerical corruption so dead WebGpuContext & WASM heap are freed
        if (useFreshWorker) {
          worker.terminate();
        } else if (persistentWorker) {
          persistentWorker.terminate();
          persistentWorker = createStageWorker();
        }
        const errText = err instanceof Error ? err.message : String(err);
        const isRecoverableGpuErr =
          hasRealOpfsModel &&
          i < tiers.length - 1 &&
          /NUMERICAL_CORRUPTION|OrtRun|MapAsyncStatus|mapAsync|device|webgpu|Instance reference|VK_ERROR|shader|createBuffer/i.test(errText);
        if (!isRecoverableGpuErr) {
          throw err;
        }
        await sleep(Math.max(config.cooldownMs, 120));
      }
    }
    throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
  };

  try {
    // --- Stage 1: SLM Prompt Director ---
    if (!config.enableSlmDirector) {
      nodes[0].state = 'done';
      nodes[0].detail = 'Direct prompt pass-through (SLM disabled)';
      emit();
    } else if (dagCache.slm && dagCache.slm.key === keys.slm_director) {
      expandedPrompt = dagCache.slm.expandedPrompt;
      usedRealSlm = dagCache.slm.usedRealSlm;
      nodes[0].state = 'cached';
      nodes[0].detail = 'DAG Cache Hit — skipped SLM load';
      emit();
    } else {
      nodes[0].state = 'running';
      nodes[0].detail = 'Spawning WebGPU SLM worker...';
      emit();
      const worker = config.policy === 'C' ? createStageWorker() : persistentWorker!;
      const res = await callWorker<{
        expandedPrompt: string;
        elapsedMs: number;
        peakGpuMB: number;
        afterTeardownGpuMB: number;
        timeline: VramTelemetrySample[];
        usedRealSlm: boolean;
        slmNote?: string;
      }>(
        worker,
        {
          type: 'RUN_SLM_DIRECTOR',
          baseUrl,
          prompt: config.prompt,
          modelId: config.slmModelId,
          policy: config.policy,
          runOriginMs,
        },
        [],
        (detail) => {
          nodes[0].detail = detail;
          emit();
        },
      );
      expandedPrompt = res.expandedPrompt;
      usedRealSlm = res.usedRealSlm;
      slmFallbackNote = res.usedRealSlm ? null : res.slmNote || 'offline';
      dagCache.slm = { key: keys.slm_director, expandedPrompt, usedRealSlm: res.usedRealSlm };
      timeline.push(...res.timeline);

      if (config.policy === 'C') {
        worker.terminate();
        await sleep(config.cooldownMs);
      }
      nodes[0].state = 'done';
      nodes[0].elapsedMs = res.elapsedMs;
      nodes[0].peakGpuMB = res.peakGpuMB;
      nodes[0].afterTeardownGpuMB = config.policy === 'C' ? 0 : res.afterTeardownGpuMB;
      nodes[0].detail = res.usedRealSlm
        ? res.slmNote
          ? `Real q4f16 SLM (${res.elapsedMs}ms) · ${res.slmNote}`
          : `Real q4f16 WebGPU SLM completed (${res.elapsedMs}ms)`
        : `Fallback (${res.slmNote || 'offline'})`;
      emit();
    }

    // --- Stage 2: CLIP Text Encode ---
    let embeddingBuf: ArrayBuffer;
    if (dagCache.clip && dagCache.clip.key === keys.clip_encode) {
      embeddingBuf = dagCache.clip.embedding.slice(0);
      if (dagCache.clip.usedRealModel) realDiffusionCount += 1;
      nodes[1].state = 'cached';
      nodes[1].detail = 'DAG Cache Hit — reused CLIP tensor';
      emit();
    } else {
      nodes[1].state = 'running';
      nodes[1].detail = 'Encoding 77-token prompt...';
      emit();
      const match = matchOpfsStageFiles(opfsNames, 'clip');
      const res = await runDiffusionStageWithFreshWorkerRecovery(
        1,
        'CLIP',
        Boolean(match.onnx),
        (epTier) => ({
          payload: {
            type: 'RUN_DIFFUSION_STAGE',
            baseUrl,
            stage: 'clip_encode',
            policy: config.policy,
            prompt: expandedPrompt,
            seed: config.seed,
            steps: config.steps,
            resolution: config.resolution,
            vaeMode: config.vaeMode,
            tileSize: config.tileSize,
            tileOverlap: config.tileOverlap,
            runOriginMs,
            opfsOnnxFile: match.onnx,
            opfsExternalFiles: match.externals,
            epTier,
          },
          transfer: [],
        }),
        true,
      );
      if (res.usedRealModel) realDiffusionCount += 1;
      if (res.executionNote) stageExecNotes.push(`CLIP: ${res.executionNote}`);
      embeddingBuf = res.outputBuffer;
      dagCache.clip = { key: keys.clip_encode, embedding: embeddingBuf.slice(0), usedRealModel: res.usedRealModel };
      timeline.push(...res.timeline);
      nodes[1].state = 'done';
      nodes[1].elapsedMs = res.elapsedMs;
      nodes[1].peakGpuMB = res.peakGpuMB;
      nodes[1].afterTeardownGpuMB = config.policy === 'C' ? 0 : res.afterTeardownGpuMB;
      nodes[1].detail = res.usedRealModel
        ? `Real OPFS CLIP (${res.executionNote || 'WebGPU'}, ${res.elapsedMs}ms)`
        : `WebGPU ONNX Proxy (${res.elapsedMs}ms)`;
      emit();
    }

    // --- Stage 3: KSampler Denoiser ---
    let latentBuf: ArrayBuffer;
    if (dagCache.unet && dagCache.unet.key === keys.ksampler_denoiser) {
      latentBuf = dagCache.unet.latent.slice(0);
      if (dagCache.unet.usedRealModel) realDiffusionCount += 1;
      nodes[2].state = 'cached';
      nodes[2].detail = 'DAG Cache Hit — reused latent (VAE-only rerun)';
      emit();
    } else {
      nodes[2].state = 'running';
      nodes[2].detail = `Denoising ${config.steps}-step latent...`;
      emit();
      const match = matchOpfsStageFiles(opfsNames, 'unet');
      const res = await runDiffusionStageWithFreshWorkerRecovery(
        2,
        'UNet',
        Boolean(match.onnx),
        (epTier) => {
          const sendEmb = embeddingBuf.slice(0);
          return {
            payload: {
              type: 'RUN_DIFFUSION_STAGE',
              baseUrl,
              stage: 'ksampler_denoiser',
              policy: config.policy,
              prompt: expandedPrompt,
              seed: config.seed,
              steps: config.steps,
              resolution: config.resolution,
              vaeMode: config.vaeMode,
              tileSize: config.tileSize,
              tileOverlap: config.tileOverlap,
              runOriginMs,
              embeddingBuffer: sendEmb,
              opfsOnnxFile: match.onnx,
              opfsExternalFiles: match.externals,
              epTier,
            },
            transfer: [sendEmb],
          };
        },
        true,
      );
      if (res.usedRealModel) realDiffusionCount += 1;
      if (res.executionNote) stageExecNotes.push(`UNet: ${res.executionNote}`);
      latentBuf = res.outputBuffer;
      dagCache.unet = { key: keys.ksampler_denoiser, latent: latentBuf.slice(0), usedRealModel: res.usedRealModel };
      timeline.push(...res.timeline);
      nodes[2].state = 'done';
      nodes[2].elapsedMs = res.elapsedMs;
      nodes[2].peakGpuMB = res.peakGpuMB;
      nodes[2].afterTeardownGpuMB = config.policy === 'C' ? 0 : res.afterTeardownGpuMB;
      nodes[2].detail = res.usedRealModel
        ? `Real OPFS UNet (${res.executionNote || 'WebGPU'}, ${res.elapsedMs}ms)`
        : `WebGPU ONNX Proxy (${res.elapsedMs}ms)`;
      emit();
    }

    // --- Stage 4: VAE Decode (TAESD vs Tiled VAE vs Full VAE) ---
    nodes[3].state = 'running';
    nodes[3].detail = `Decoding latent via ${config.vaeMode}...`;
    emit();
    // Prefer full_vae for full/tiled if imported, otherwise fall back cleanly to taesd_decoder.onnx (which supports dynamic tiling!)
    const vaeMatch =
      config.vaeMode === 'taesd'
        ? matchOpfsStageFiles(opfsNames, 'taesd')
        : matchOpfsStageFiles(opfsNames, 'full_vae').onnx
          ? matchOpfsStageFiles(opfsNames, 'full_vae')
          : matchOpfsStageFiles(opfsNames, 'taesd');
    const vaeRes = await runDiffusionStageWithFreshWorkerRecovery(3, 'VAE', Boolean(vaeMatch.onnx), (epTier) => {
      const sendLatent = latentBuf.slice(0);
      return {
        payload: {
          type: 'RUN_DIFFUSION_STAGE',
          baseUrl,
          stage: 'vae_decode',
          policy: config.policy,
          prompt: expandedPrompt,
          seed: config.seed,
          steps: config.steps,
          resolution: config.resolution,
          vaeMode: config.vaeMode,
          tileSize: config.tileSize,
          tileOverlap: config.tileOverlap,
          runOriginMs,
          latentBuffer: sendLatent,
          opfsOnnxFile: vaeMatch.onnx,
          opfsExternalFiles: vaeMatch.externals,
          epTier,
        },
        transfer: [sendLatent],
      };
    });
    if (vaeRes.usedRealModel) realDiffusionCount += 1;
    if (vaeRes.executionNote) stageExecNotes.push(`VAE: ${vaeRes.executionNote}`);
    tileCount = vaeRes.tileCount || 1;
    timeline.push(...vaeRes.timeline);

    const w = vaeRes.outputWidth || config.resolution;
    const h = vaeRes.outputHeight || config.resolution;
    imageDataUrl = rgbaToDataUrl(new Uint8ClampedArray(vaeRes.outputBuffer), w, h);

    nodes[3].state = 'done';
    nodes[3].elapsedMs = vaeRes.elapsedMs;
    nodes[3].peakGpuMB = vaeRes.peakGpuMB;
    nodes[3].afterTeardownGpuMB = config.policy === 'C' ? 0 : vaeRes.afterTeardownGpuMB;
    nodes[3].detail = vaeRes.usedRealModel
      ? `Real OPFS ${config.vaeMode.toUpperCase()} (${vaeRes.executionNote || 'WebGPU'}, ${tileCount} tiles, ${vaeRes.elapsedMs}ms)`
      : `WebGPU ${config.vaeMode.toUpperCase()} Proxy (${tileCount} tiles, ${vaeRes.elapsedMs}ms)`;
    emit();

    const peakGpuMB = Math.max(...nodes.map((n) => n.peakGpuMB), 0);
    const endResidualGpuMB = config.policy === 'C' ? 0 : nodes[3].afterTeardownGpuMB;
    const slmSummaryPrefix = config.enableSlmDirector
      ? usedRealSlm
        ? 'Stage 1 ran real WebGPU q4f16 SLM; '
        : `Stage 1 SLM fell back (${slmFallbackNote || 'device/binding limit'}); `
      : '';
    const execSummarySuffix = stageExecNotes.length > 0 ? ` [${stageExecNotes.join(' · ')}]` : '';

    return {
      runId: `run_${Date.now()}`,
      mode: realDiffusionCount === 3 ? 'real-onnx' : 'real-slm-plus-synthetic-onnx',
      expandedPrompt,
      imageDataUrl,
      width: w,
      height: h,
      totalMs: Number((performance.now() - wallStart).toFixed(1)),
      peakGpuMB: Number(peakGpuMB.toFixed(2)),
      endResidualGpuMB: Number(endResidualGpuMB.toFixed(2)),
      nodes,
      timeline,
      tileCount,
      note:
        realDiffusionCount === 3
          ? `${slmSummaryPrefix}All 3 diffusion stages ran on real OPFS ONNX weights.${execSummarySuffix}`
          : `${slmSummaryPrefix}Diffusion stages ran real WebGPU ONNX memory/tiling proxies (import Colab SDXS/TAESD ONNX shards into OPFS in Tab 4 to switch automatically to photoreal weights).`,
    };
  } finally {
    if (persistentWorker) {
      try {
        await callWorker(persistentWorker, { type: 'CLEANUP_ALL' });
      } catch {
        // Ignore
      }
      persistentWorker.terminate();
    }
  }
}
