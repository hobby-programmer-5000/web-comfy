/// <reference lib="webworker" />

import * as ort from 'onnxruntime-web/webgpu';
import {
  createVramLedger,
  destroyAllTrackedWorkerGpuDevices,
  installGlobalWebGpuVramInterceptor,
  readJsHeapMB,
  type VramLedger,
} from '../vramProxy';
import { readOpfsFileInWorker, writeOpfsFileInWorker } from '../opfsStore';
import { generateSyntheticExternalOnnxStage, generateTinyAnchorOnnx } from '../syntheticOnnx';
import {
  blendDecodedRgbTiles,
  buildEulerSchedule,
  generateGaussianLatent,
  renderPromptConditionedPreviewRgb,
  rgbTensorToRgba,
  splitLatentIntoTiles,
  stepEulerEpsilon,
} from '../diffusionMath';
import { encodePromptToClipIds, type ClipTokenizerData } from '../clipTokenizer';
import { sanitizeSlmExpandedPrompt } from '../slmGuard';
import type { MemoryPolicy, StageMetric, VaeDecodeMode, VramTelemetrySample } from '../../types/webcomfy';

function float16BitsToFloat32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 31) {
    return f ? NaN : (s ? -Infinity : Infinity);
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

async function onnxTensorToFloat32(tensor: ort.Tensor): Promise<Float32Array> {
  const raw = await tensor.getData();
  if (raw instanceof Float32Array) {
    return new Float32Array(raw);
  }
  if (tensor.type === 'float16' && raw instanceof Uint16Array) {
    const out = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i++) {
      out[i] = float16BitsToFloat32(raw[i]);
    }
    return out;
  }
  return Float32Array.from(raw as ArrayLike<number>);
}

interface WorkerState {
  ledger: VramLedger;
  device: GPUDevice | null;
  anchorSession: ort.InferenceSession | null;
  backend: 'webgpu' | 'wasm';
  ortConfigured: boolean;
  lastDeviceLostReason: string | null;
  subgroupsDisabledReason: string | null;
}

const WORKER_UA = typeof navigator !== 'undefined' ? navigator.userAgent || '' : '';
const IS_ANDROID_WORKER = /Android/i.test(WORKER_UA);
const IS_IOS_WORKER = /iPhone|iPad|iPod/i.test(WORKER_UA);

const state: WorkerState = {
  ledger: createVramLedger(),
  device: null,
  anchorSession: null,
  backend: 'webgpu',
  ortConfigured: false,
  lastDeviceLostReason: null,
  subgroupsDisabledReason: null,
};

// Install prototype-level GPU buffer/texture/device interception BEFORE any ORT Web initialization
installGlobalWebGpuVramInterceptor(state.ledger);

function configureOrtEnv(baseUrl: string): void {
  if (state.ortConfigured) return;
  const wasmPrefix = new URL('ort/', baseUrl).href;
  ort.env.wasm.wasmPaths = wasmPrefix;
  ort.env.wasm.proxy = false;
  // Never request multi-threaded WASM unless SharedArrayBuffer / COI is actually active
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 2)
    : 1;
  ort.env.logLevel = 'error';
  state.ortConfigured = true;
}

async function ensureInstrumentedGpuDevice(
  forceNew = false,
  featureMode: 'auto' | 'safe-no-features' = 'auto',
): Promise<'webgpu' | 'wasm'> {
  if (!('gpu' in navigator) || !navigator.gpu) {
    state.backend = 'wasm';
    return 'wasm';
  }
  if (state.device && !forceNew && featureMode === 'auto') {
    state.backend = 'webgpu';
    return 'webgpu';
  }
  if (forceNew) {
    destroyAllTrackedWorkerGpuDevices();
    if (state.device) {
      try {
        state.device.destroy();
      } catch {
        // Already destroyed
      }
      state.device = null;
    }
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      state.backend = 'wasm';
      return 'wasm';
    }
    const info = (adapter as GPUAdapter & { info?: { vendor?: string; architecture?: string; description?: string } }).info;
    const gpuTag = `${info?.vendor || ''} ${info?.architecture || ''} ${info?.description || ''}`.toLowerCase();
    const isAdrenoOrAndroid = IS_ANDROID_WORKER || gpuTag.includes('adreno') || gpuTag.includes('qualcomm');

    const reqFeatures: GPUFeatureName[] = [];
    const featSet = adapter.features as ReadonlySet<string>;
    state.subgroupsDisabledReason = null;
    if (featureMode === 'auto') {
      if (featSet.has('shader-f16')) reqFeatures.push('shader-f16');
      // On Android Qualcomm Adreno Vulkan drivers, ORT WebGPU subgroup MatMulNBits shaders can crash
      // libllvm-qgl.so mid-OrtRun() with DeviceLost / MapAsyncStatus=4. Skip subgroups on Adreno/Android.
      if (featSet.has('subgroups') && !isAdrenoOrAndroid) {
        reqFeatures.push('subgroups' as GPUFeatureName);
      } else if (featSet.has('subgroups') && isAdrenoOrAndroid) {
        state.subgroupsDisabledReason = 'Adreno/Android no-subgroups';
      }
    }

    const safeMaxBuffer = Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024);
    const safeMaxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize, 512 * 1024 * 1024);

    const rawDevice = await adapter.requestDevice({
      requiredFeatures: reqFeatures,
      requiredLimits: {
        maxBufferSize: safeMaxBuffer,
        maxStorageBufferBindingSize: safeMaxStorage,
      },
    });

    state.lastDeviceLostReason = null;
    rawDevice.lost.then((lostInfo) => {
      if (lostInfo.reason !== 'destroyed') {
        state.lastDeviceLostReason = `${lostInfo.reason || 'unknown'}: ${lostInfo.message || 'GPU device lost'}`;
        state.device = null;
      }
    });

    state.device = rawDevice;
    // Inject our GPUDevice directly into onnxruntime-web's WebGPU EP
    try {
      ort.env.webgpu.device = rawDevice;
    } catch {
      // If ORT Web already bound an earlier device in this worker (Policy B edge case),
      // keep executing and let telemetry accurately reflect actual behavior.
    }
    state.backend = 'webgpu';
    return 'webgpu';
  } catch {
    state.backend = 'wasm';
    return 'wasm';
  }
}

async function ensureAnchorSessionIfNeeded(policy: MemoryPolicy, keepAnchor: boolean): Promise<void> {
  if (policy !== 'A' || !keepAnchor || state.anchorSession) return;
  const anchorBytes = generateTinyAnchorOnnx();
  state.anchorSession = await ort.InferenceSession.create(anchorBytes, {
    executionProviders: state.backend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
  });
  const x = new ort.Tensor('float32', new Float32Array(64).fill(1), [1, 64]);
  const out = await state.anchorSession.run({ X: x });
  x.dispose();
  for (const val of Object.values(out)) {
    (val as ort.Tensor).dispose();
  }
}

async function runSyntheticOnnxStage(msg: {
  baseUrl: string;
  stageId: string;
  stageName: string;
  weightMB: number;
  chunkSizeMB: number;
  policy: MemoryPolicy;
  keepAnchorSessionInPolicyA: boolean;
  runOriginMs: number;
}): Promise<{ metric: StageMetric; timeline: VramTelemetrySample[]; backendUsed: 'webgpu' | 'wasm' }> {
  configureOrtEnv(msg.baseUrl);
  const timeline: VramTelemetrySample[] = [];
  const stageStart = performance.now();
  const relMs = () => Math.max(0, performance.timeOrigin + performance.now() - msg.runOriginMs);

  const backendUsed = await ensureInstrumentedGpuDevice(msg.policy === 'B' && !state.device);
  await ensureAnchorSessionIfNeeded(msg.policy, msg.keepAnchorSessionInPolicyA);

  const onnxFileName = `bench_${msg.stageId}_${msg.weightMB}mb.onnx`;
  const dataFileName = `bench_${msg.stageId}_${msg.weightMB}mb.onnx.data`;
  const chunkBytes = Math.max(4, msg.chunkSizeMB) * 1024 * 1024;

  // Ensure external shard exists in OPFS (cached across policies for fair read timing)
  let onnxBytes: Uint8Array;
  let weightBytes: Uint8Array;
  let opfsReadMs = 0;

  try {
    const rOnnx = await readOpfsFileInWorker(onnxFileName, chunkBytes);
    const rData = await readOpfsFileInWorker(dataFileName, chunkBytes);
    onnxBytes = rOnnx.data;
    weightBytes = rData.data;
    opfsReadMs = rOnnx.readMs + rData.readMs;
  } catch {
    // Scope synthetic generator arrays tightly so GC can reclaim them before reading back from OPFS (iOS Jetsam safety)
    {
      const synth = generateSyntheticExternalOnnxStage(
        `bench_${msg.stageId}_${msg.weightMB}mb`,
        msg.weightMB,
      );
      await writeOpfsFileInWorker(onnxFileName, synth.onnxBytes, chunkBytes);
      await writeOpfsFileInWorker(dataFileName, synth.externalWeightBytes, chunkBytes);
    }
    const rOnnx = await readOpfsFileInWorker(onnxFileName, chunkBytes);
    const rData = await readOpfsFileInWorker(dataFileName, chunkBytes);
    onnxBytes = rOnnx.data;
    weightBytes = rData.data;
    opfsReadMs = rOnnx.readMs + rData.readMs;
  }

  timeline.push(state.ledger.makeSample(relMs(), msg.stageId, 'opfs-read', readJsHeapMB()));

  const initStart = performance.now();
  const session = await ort.InferenceSession.create(onnxBytes, {
    executionProviders: backendUsed === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'],
    enableCpuMemArena: false,
    externalData: [
      {
        path: dataFileName,
        data: weightBytes,
      },
    ],
  });
  const sessionInitMs = performance.now() - initStart;
  timeline.push(state.ledger.makeSample(relMs(), msg.stageId, 'session-created', readJsHeapMB()));

  // Release JS-side weight reference promptly after ORT session upload
  weightBytes = new Uint8Array(0);
  onnxBytes = new Uint8Array(0);

  const infStart = performance.now();
  const inputX = new ort.Tensor('float32', new Float32Array(16 * 1024).fill(1.0), [16, 1024]);
  const outputs = await session.run({ X: inputX });
  const outTensor = outputs.Y as ort.Tensor;
  const outData = (await outTensor.getData()) as Float32Array;
  let checksum = 0;
  for (let i = 0; i < outData.length; i++) {
    checksum += outData[i];
  }
  const inferenceMs = performance.now() - infStart;
  const stagePeakGpuMB = state.ledger.getSnapshot().peakMB;
  timeline.push(state.ledger.makeSample(relMs(), msg.stageId, 'inference-done', readJsHeapMB()));

  const tdStart = performance.now();
  inputX.dispose();
  outTensor.dispose();
  await session.release();

  const afterReleaseSnap = state.ledger.getSnapshot();
  timeline.push(state.ledger.makeSample(relMs(), msg.stageId, 'after-release', readJsHeapMB(), true));

  // Policy B & C explicitly destroy all tracked GPUDevices to force driver-level VRAM reclamation.
  // Policy A intentionally stops at session.release() to expose #34237 retention behavior.
  if (msg.policy === 'B' || msg.policy === 'C') {
    destroyAllTrackedWorkerGpuDevices();
    if (state.device) {
      try {
        state.device.destroy();
      } catch {
        // Already destroyed
      }
      state.device = null;
    }
    timeline.push(state.ledger.makeSample(relMs(), msg.stageId, 'after-device-destroy', readJsHeapMB()));
  }

  const teardownMs = performance.now() - tdStart;
  const afterTdSnap = state.ledger.getSnapshot();

  const metric: StageMetric = {
    stageId: msg.stageId,
    stageName: msg.stageName,
    weightMB: msg.weightMB,
    opfsReadMs: Number(opfsReadMs.toFixed(1)),
    sessionInitMs: Number(sessionInitMs.toFixed(1)),
    inferenceMs: Number(inferenceMs.toFixed(1)),
    teardownMs: Number(teardownMs.toFixed(1)),
    totalMs: Number((performance.now() - stageStart).toFixed(1)),
    peakGpuMB: stagePeakGpuMB,
    afterReleaseGpuMB: afterReleaseSnap.activeMB,
    afterTeardownGpuMB: afterTdSnap.activeMB,
    jsHeapMB: readJsHeapMB(),
    checksum: Number(checksum.toFixed(4)),
    cacheHit: false,
    workerRecycled: msg.policy === 'C',
    status: 'ok',
  };

  return { metric, timeline, backendUsed };
}

async function runSlmDirectorStage(msg: {
  baseUrl?: string;
  prompt: string;
  modelId: string;
  policy: MemoryPolicy;
  runOriginMs: number;
}): Promise<{
  expandedPrompt: string;
  elapsedMs: number;
  peakGpuMB: number;
  afterTeardownGpuMB: number;
  timeline: VramTelemetrySample[];
  usedRealSlm: boolean;
  slmNote?: string;
}> {
  const t0 = performance.now();
  const relMs = () => Math.max(0, performance.timeOrigin + performance.now() - msg.runOriginMs);
  const timeline: VramTelemetrySample[] = [];

  // Mobile Safari 26 Metal safety: cap prompt characters so prefill stays safely under 256 tokens
  const safePrompt = msg.prompt.trim().slice(0, 320);

  try {
    const { pipeline, env } = await import('@huggingface/transformers');
    env.allowLocalModels = false;
    env.useBrowserCache = true;
    if (msg.baseUrl && env.backends?.onnx?.wasm) {
      env.backends.onnx.wasm.wasmPaths = new URL('ort/', msg.baseUrl).href;
      env.backends.onnx.wasm.numThreads = self.crossOriginIsolated
        ? Math.min(4, navigator.hardwareConcurrency || 2)
        : 1;
    }

    const hasGpu = typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
    self.postMessage({ type: 'PROGRESS', stageId: 'slm_director', detail: `Loading ${msg.modelId} (q4f16)...` });

    const generator = await pipeline('text-generation', msg.modelId, {
      device: hasGpu ? 'webgpu' : 'wasm',
      dtype: hasGpu ? 'q4f16' : 'q8',
      progress_callback: (p: { status?: string; file?: string; progress?: number }) => {
        if (p.status === 'progress' && typeof p.progress === 'number') {
          self.postMessage({
            type: 'PROGRESS',
            stageId: 'slm_director',
            detail: `Downloading ${p.file || 'SLM shard'} (${Math.round(p.progress)}%)`,
          });
        } else if (p.status === 'ready') {
          self.postMessage({
            type: 'PROGRESS',
            stageId: 'slm_director',
            detail: 'Model ready — generating expanded prompt on WebGPU...',
          });
        }
      },
    });

    timeline.push(state.ledger.makeSample(relMs(), 'slm_director', 'slm-loaded', readJsHeapMB()));

    const isQwen3 = msg.modelId.toLowerCase().includes('qwen3');
    const instructionText =
      `${isQwen3 ? '/no_think\n' : ''}Rewrite the following idea into one concise comma-separated image generation prompt (subject, lighting, camera lens, atmosphere, max 35 words). Output ONLY the prompt, no explanations:\n${safePrompt}`;

    const hasChatTemplate = Boolean(
      (generator as { tokenizer?: { chat_template?: unknown } }).tokenizer?.chat_template,
    );
    const modelInput = hasChatTemplate
      ? [{ role: 'user', content: instructionText }]
      : `Visual image prompt for "${safePrompt}": detailed photography,`;

    const result = await generator(modelInput as unknown as string, {
      max_new_tokens: 56,
      do_sample: false,
      repetition_penalty: 1.2,
      no_repeat_ngram_size: 3,
      return_full_text: false,
    });

    let expanded = safePrompt;
    let guardNote: string | undefined;
    if (Array.isArray(result) && result.length > 0) {
      const first = result[0] as {
        generated_text?: string | Array<{ role?: string; content?: string }>;
      };
      let rawText = '';
      if (typeof first.generated_text === 'string') {
        rawText = first.generated_text;
      } else if (Array.isArray(first.generated_text)) {
        const lastMsg = first.generated_text[first.generated_text.length - 1];
        rawText = typeof lastMsg?.content === 'string' ? lastMsg.content : '';
      }
      const checked = sanitizeSlmExpandedPrompt(safePrompt, rawText, hasChatTemplate);
      expanded = checked.prompt;
      guardNote = checked.reason;
    }

    const peakGpuMB = state.ledger.getSnapshot().peakMB;
    timeline.push(state.ledger.makeSample(relMs(), 'slm_director', 'slm-generated', readJsHeapMB()));

    if (typeof (generator as { dispose?: () => Promise<void> }).dispose === 'function') {
      await (generator as { dispose: () => Promise<void> }).dispose();
    }
    timeline.push(state.ledger.makeSample(relMs(), 'slm_director', 'after-release', readJsHeapMB(), true));

    if (msg.policy === 'B' || msg.policy === 'C') {
      destroyAllTrackedWorkerGpuDevices();
      if (state.device) {
        try {
          state.device.destroy();
        } catch {
          // Ignore
        }
        state.device = null;
      }
      timeline.push(state.ledger.makeSample(relMs(), 'slm_director', 'after-device-destroy', readJsHeapMB()));
    }

    return {
      expandedPrompt: expanded,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      peakGpuMB,
      afterTeardownGpuMB: state.ledger.getSnapshot().activeMB,
      timeline,
      usedRealSlm: true,
      slmNote: guardNote,
    };
  } catch (err) {
    const errMsg = err instanceof Error ? err.message : String(err);
    // Graceful deterministic fallback if offline or HF blocked
    const fallback = `${safePrompt}, crisp studio rim lighting, 35mm lens, shallow depth of field, ultra-detailed texture`;
    timeline.push(state.ledger.makeSample(relMs(), 'slm_director', 'slm-fallback', readJsHeapMB()));
    return {
      expandedPrompt: fallback,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      peakGpuMB: state.ledger.getSnapshot().peakMB,
      afterTeardownGpuMB: state.ledger.getSnapshot().activeMB,
      timeline,
      usedRealSlm: false,
      slmNote: errMsg.slice(0, 140),
    };
  }
}

async function runDiffusionPipelineStage(msg: {
  baseUrl: string;
  stage: 'clip_encode' | 'ksampler_denoiser' | 'vae_decode';
  policy: MemoryPolicy;
  prompt: string;
  seed: number;
  steps: number;
  resolution: number;
  vaeMode: VaeDecodeMode;
  tileSize: number;
  tileOverlap: number;
  runOriginMs: number;
  latentBuffer?: ArrayBuffer;
  embeddingBuffer?: ArrayBuffer;
  opfsOnnxFile?: string;
  opfsExternalFiles?: string[];
}): Promise<{
  stage: string;
  usedRealModel: boolean;
  elapsedMs: number;
  peakGpuMB: number;
  afterTeardownGpuMB: number;
  tileCount: number;
  timeline: VramTelemetrySample[];
  outputBuffer: ArrayBuffer;
  outputWidth?: number;
  outputHeight?: number;
  executionNote?: string;
}> {
  configureOrtEnv(msg.baseUrl);
  const t0 = performance.now();
  const relMs = () => Math.max(0, performance.timeOrigin + performance.now() - msg.runOriginMs);
  const timeline: VramTelemetrySample[] = [];
  const backendUsed = await ensureInstrumentedGpuDevice(false);

  const latentH = Math.max(16, Math.floor(msg.resolution / 8));
  const latentW = Math.max(16, Math.floor(msg.resolution / 8));

  const cleanupDevice = async (sess: ort.InferenceSession | null) => {
    if (sess) {
      try {
        await sess.release();
      } catch {
        // Session may already be invalidated after GPU device loss
      }
    }
    timeline.push(state.ledger.makeSample(relMs(), msg.stage, 'after-release', readJsHeapMB(), true));
    if (msg.policy === 'B' || msg.policy === 'C') {
      destroyAllTrackedWorkerGpuDevices();
      if (state.device) {
        try {
          state.device.destroy();
        } catch {
          // Ignore
        }
        state.device = null;
      }
      timeline.push(state.ledger.makeSample(relMs(), msg.stage, 'after-device-destroy', readJsHeapMB()));
    }
  };

  type EpTier = 'webgpu-auto' | 'webgpu-safe' | 'wasm';

  const openOpfsSession = async (tier: EpTier): Promise<ort.InferenceSession> => {
    if (tier === 'webgpu-auto') {
      await ensureInstrumentedGpuDevice(false, 'auto');
    } else if (tier === 'webgpu-safe') {
      await ensureInstrumentedGpuDevice(true, 'safe-no-features');
    } else {
      destroyAllTrackedWorkerGpuDevices();
      if (state.device) {
        try {
          state.device.destroy();
        } catch {
          // Ignore
        }
        state.device = null;
      }
    }

    const onnxRes = await readOpfsFileInWorker(msg.opfsOnnxFile!);
    const externalData: Array<{ path: string; data: Uint8Array }> = [];
    for (const extFile of msg.opfsExternalFiles || []) {
      const extRes = await readOpfsFileInWorker(extFile);
      externalData.push({ path: extFile, data: extRes.data });
    }
    timeline.push(state.ledger.makeSample(relMs(), msg.stage, 'opfs-read', readJsHeapMB()));

    const executionProviders = tier === 'wasm' ? ['wasm'] : state.backend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];
    const sess = await ort.InferenceSession.create(onnxRes.data, {
      executionProviders,
      enableCpuMemArena: false,
      ...(externalData.length > 0 ? { externalData } : {}),
    });
    // Promptly drop JS references to 250-430MB external weight buffers before OrtRun() (crucial on UMA mobile RAM)
    externalData.length = 0;
    timeline.push(state.ledger.makeSample(relMs(), msg.stage, 'session-created', readJsHeapMB()));
    return sess;
  };

  const executeRealOpfsWithRecovery = async <T,>(
    stageLabel: string,
    runner: (sess: ort.InferenceSession) => Promise<T>,
  ): Promise<{ value: T; peakGpuMB: number; executionNote: string } | null> => {
    if (!msg.opfsOnnxFile) return null;

    const tiers: EpTier[] =
      backendUsed === 'webgpu' ? ['webgpu-auto', 'webgpu-safe', 'wasm'] : ['wasm'];
    let lastErr: unknown = null;

    for (let idx = 0; idx < tiers.length; idx++) {
      const tier = tiers[idx];
      let sess: ort.InferenceSession | null = null;
      try {
        if (tier === 'webgpu-safe') {
          self.postMessage({
            type: 'PROGRESS',
            stageId: msg.stage,
            detail: `${stageLabel}: WebGPU device lost — retrying safe WebGPU (no-f16/no-subgroups)...`,
          });
        } else if (tier === 'wasm' && idx > 0) {
          self.postMessage({
            type: 'PROGRESS',
            stageId: msg.stage,
            detail: `${stageLabel}: WebGPU lost on mobile GPU — recovering on WASM CPU...`,
          });
        }
        sess = await openOpfsSession(tier);
        const value = await runner(sess);
        const peakGpuMB = state.ledger.getSnapshot().peakMB;
        await cleanupDevice(sess);
        const executionNote =
          tier === 'webgpu-auto'
            ? state.subgroupsDisabledReason
              ? `WebGPU (${state.subgroupsDisabledReason})`
              : 'WebGPU'
            : tier === 'webgpu-safe'
              ? 'WebGPU safe FP32 recovery'
              : idx > 0
                ? 'WASM recovery (after WebGPU device lost)'
                : 'WASM';
        return { value, peakGpuMB, executionNote };
      } catch (err) {
        lastErr = err;
        await cleanupDevice(sess);
        const errText = err instanceof Error ? err.message : String(err);
        // Only retry across tiers for WebGPU runtime/device-loss errors; missing OPFS files abort immediately
        const isRecoverableGpuErr =
          tier !== 'wasm' &&
          /OrtRun|MapAsyncStatus|mapAsync|device|webgpu|Instance reference|VK_ERROR|shader|createBuffer/i.test(errText);
        if (!isRecoverableGpuErr) {
          throw new Error(`[${stageLabel}] ${errText}`);
        }
      }
    }

    const lostSuffix = state.lastDeviceLostReason ? ` (${state.lastDeviceLostReason})` : '';
    throw new Error(
      `[${stageLabel}] ${lastErr instanceof Error ? lastErr.message : String(lastErr)}${lostSuffix}`,
    );
  };

  if (msg.stage === 'clip_encode') {
    let tokData: ClipTokenizerData | null = null;
    try {
      const tokRes = await readOpfsFileInWorker('clip_tokenizer.json');
      tokData = JSON.parse(new TextDecoder().decode(tokRes.data)) as ClipTokenizerData;
    } catch {
      tokData = null;
    }

    const tokenIds = encodePromptToClipIds(msg.prompt, tokData);
    const realRes = await executeRealOpfsWithRecovery('CLIP', async (realSess) => {
      const inputName = realSess.inputNames[0] || 'input_ids';
      const inputTensor = new ort.Tensor('int64', tokenIds, [1, tokenIds.length]);
      try {
        const outMap = await realSess.run({ [inputName]: inputTensor });
        const firstOut = outMap[realSess.outputNames[0]] as ort.Tensor;
        try {
          return await onnxTensorToFloat32(firstOut);
        } finally {
          firstOut.dispose();
        }
      } finally {
        inputTensor.dispose();
      }
    });
    if (realRes) {
      return {
        stage: msg.stage,
        usedRealModel: true,
        elapsedMs: Number((performance.now() - t0).toFixed(1)),
        peakGpuMB: realRes.peakGpuMB,
        afterTeardownGpuMB: state.ledger.getSnapshot().activeMB,
        tileCount: 1,
        timeline,
        outputBuffer: realRes.value.buffer,
        executionNote: realRes.executionNote,
      };
    }

    // Real WebGPU ONNX synthetic proxy stage (lighter 8MB on iOS Safari to stay under Jetsam)
    const clipProxyMB = IS_IOS_WORKER ? 8 : 16;
    const synthRes = await runSyntheticOnnxStage({
      baseUrl: msg.baseUrl,
      stageId: 'dag_clip',
      stageName: `CLIP Text Encoder (${clipProxyMB}MB WebGPU Proxy)`,
      weightMB: clipProxyMB,
      chunkSizeMB: clipProxyMB,
      policy: msg.policy,
      keepAnchorSessionInPolicyA: false,
      runOriginMs: msg.runOriginMs,
    });
    const emb = new Float32Array(77 * 768);
    for (let i = 0; i < emb.length; i++) {
      const tok = Number(tokenIds[i % 77]);
      emb[i] = Math.sin(tok * 0.013 + i * 0.001) * 0.25;
    }
    return {
      stage: msg.stage,
      usedRealModel: false,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      peakGpuMB: synthRes.metric.peakGpuMB,
      afterTeardownGpuMB: synthRes.metric.afterTeardownGpuMB,
      tileCount: 1,
      timeline: synthRes.timeline,
      outputBuffer: emb.buffer,
    };
  }

  if (msg.stage === 'ksampler_denoiser') {
    const schedule = buildEulerSchedule(msg.steps);
    const initialLatent = generateGaussianLatent(4, latentH, latentW, msg.seed);

    if (msg.opfsOnnxFile && msg.embeddingBuffer) {
      const embSource = new Float32Array(msg.embeddingBuffer);
      const realRes = await executeRealOpfsWithRecovery('UNet', async (realSess) => {
        let sample = new Float32Array(initialLatent);
        // EulerDiscreteScheduler scales initial standard normal noise by init_noise_sigma (= sigma[0])
        const initSigma = schedule.sigmas[0];
        for (let i = 0; i < sample.length; i++) sample[i] *= initSigma;

        const embTensor = new ort.Tensor('float32', embSource, [1, 77, Math.floor(embSource.length / 77)]);
        try {
          for (let s = 0; s < schedule.timesteps.length; s++) {
            const sigma = schedule.sigmas[s];
            const sigmaNext = schedule.sigmas[s + 1];
            const scale = 1 / Math.sqrt(sigma * sigma + 1);
            const scaled = new Float32Array(sample.length);
            for (let i = 0; i < sample.length; i++) scaled[i] = sample[i] * scale;

            const sampleTensor = new ort.Tensor('float32', scaled, [1, 4, latentH, latentW]);
            const tTensor = new ort.Tensor('float32', new Float32Array([schedule.timesteps[s]]), [1]);
            const feeds: Record<string, ort.Tensor> = {};
            for (const name of realSess.inputNames) {
              if (name.includes('sample')) feeds[name] = sampleTensor;
              else if (name.includes('time')) feeds[name] = tTensor;
              else feeds[name] = embTensor;
            }
            try {
              const out = await realSess.run(feeds);
              const epsTensor = out[realSess.outputNames[0]] as ort.Tensor;
              try {
                const eps = await onnxTensorToFloat32(epsTensor);
                sample = stepEulerEpsilon(sample, eps, sigma, sigmaNext);
              } finally {
                epsTensor.dispose();
              }
            } finally {
              sampleTensor.dispose();
              tTensor.dispose();
            }
          }
          return sample;
        } finally {
          embTensor.dispose();
        }
      });

      if (realRes) {
        return {
          stage: msg.stage,
          usedRealModel: true,
          elapsedMs: Number((performance.now() - t0).toFixed(1)),
          peakGpuMB: realRes.peakGpuMB,
          afterTeardownGpuMB: state.ledger.getSnapshot().activeMB,
          tileCount: 1,
          timeline,
          outputBuffer: realRes.value.buffer,
          executionNote: realRes.executionNote,
        };
      }
    }

    let sample = new Float32Array(initialLatent);
    const unetProxyMB = IS_IOS_WORKER ? 8 : 32;
    const synthRes = await runSyntheticOnnxStage({
      baseUrl: msg.baseUrl,
      stageId: 'dag_unet',
      stageName: `SDXS 1-Step Denoiser (${unetProxyMB}MB WebGPU Proxy)`,
      weightMB: unetProxyMB,
      chunkSizeMB: IS_IOS_WORKER ? 8 : 16,
      policy: msg.policy,
      keepAnchorSessionInPolicyA: false,
      runOriginMs: msg.runOriginMs,
    });
    // Apply deterministic Euler denoising step on latent
    const eps = new Float32Array(sample.length);
    for (let i = 0; i < sample.length; i++) {
      eps[i] = Math.tanh(sample[i] * 0.35);
    }
    sample = stepEulerEpsilon(sample, eps, schedule.sigmas[0], schedule.sigmas[1] ?? 0);
    return {
      stage: msg.stage,
      usedRealModel: false,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      peakGpuMB: synthRes.metric.peakGpuMB,
      afterTeardownGpuMB: synthRes.metric.afterTeardownGpuMB,
      tileCount: 1,
      timeline: synthRes.timeline,
      outputBuffer: sample.buffer,
    };
  }

  // Stage 4: VAE Decode (TAESD vs Tiled Full VAE vs Untiled Full VAE)
  const latent = msg.latentBuffer
    ? new Float32Array(msg.latentBuffer)
    : generateGaussianLatent(4, latentH, latentW, msg.seed);

  const tiles =
    msg.vaeMode === 'tiled-vae'
      ? splitLatentIntoTiles(latent, 4, latentH, latentW, msg.tileSize, msg.tileOverlap)
      : [{ index: 0, x0: 0, y0: 0, width: latentW, height: latentH, data: latent }];

  const realVaeRes = await executeRealOpfsWithRecovery('VAE', async (realSess) => {
    const decodedTiles: Array<{ x0: number; y0: number; width: number; height: number; rgbData: Float32Array }> = [];
    const inputName = realSess.inputNames[0] || 'latent_sample';

    for (const tile of tiles) {
      const inTensor = new ort.Tensor('float32', tile.data, [1, 4, tile.height, tile.width]);
      try {
        const outMap = await realSess.run({ [inputName]: inTensor });
        const rgbOut = outMap[realSess.outputNames[0]] as ort.Tensor;
        try {
          const rgbData = await onnxTensorToFloat32(rgbOut);
          decodedTiles.push({
            x0: tile.x0,
            y0: tile.y0,
            width: tile.width,
            height: tile.height,
            rgbData,
          });
        } finally {
          rgbOut.dispose();
        }
      } finally {
        inTensor.dispose();
      }
    }

    const fullRgb =
      tiles.length > 1
        ? blendDecodedRgbTiles(decodedTiles, msg.resolution, msg.resolution, 8, msg.tileOverlap)
        : decodedTiles[0].rgbData;
    // Exported TinyVaeDecodeWrapper / FullVaeWrapper both emit standard [-1, 1] RGB tensors
    return rgbTensorToRgba(fullRgb, msg.resolution, msg.resolution, 'minus1-to-1');
  });

  if (realVaeRes) {
    return {
      stage: msg.stage,
      usedRealModel: true,
      elapsedMs: Number((performance.now() - t0).toFixed(1)),
      peakGpuMB: realVaeRes.peakGpuMB,
      afterTeardownGpuMB: state.ledger.getSnapshot().activeMB,
      tileCount: tiles.length,
      timeline,
      outputBuffer: realVaeRes.value.buffer as ArrayBuffer,
      outputWidth: msg.resolution,
      outputHeight: msg.resolution,
      executionNote: realVaeRes.executionNote,
    };
  }

  // Real WebGPU proxy workload reflecting TAESD (~4MB) vs Tiled VAE (~16MB) vs Full VAE (~48MB; scaled down on iOS)
  const vaeWeightMB = IS_IOS_WORKER
    ? msg.vaeMode === 'taesd'
      ? 4
      : msg.vaeMode === 'tiled-vae'
        ? 8
        : 16
    : msg.vaeMode === 'taesd'
      ? 4
      : msg.vaeMode === 'tiled-vae'
        ? 16
        : 48;
  const synthRes = await runSyntheticOnnxStage({
    baseUrl: msg.baseUrl,
    stageId: `dag_vae_${msg.vaeMode}`,
    stageName: `VAE Decode (${msg.vaeMode})`,
    weightMB: vaeWeightMB,
    chunkSizeMB: IS_IOS_WORKER ? 8 : 16,
    policy: msg.policy,
    keepAnchorSessionInPolicyA: false,
    runOriginMs: msg.runOriginMs,
  });

  const decodedTiles = tiles.map((tile) => {
    const pxW = tile.width * 8;
    const pxH = tile.height * 8;
    const rgbData = renderPromptConditionedPreviewRgb(
      msg.prompt,
      msg.seed,
      pxH,
      pxW,
      tile.data,
      tile.height,
      tile.width,
    );
    return { x0: tile.x0, y0: tile.y0, width: tile.width, height: tile.height, rgbData };
  });

  const fullRgb =
    tiles.length > 1
      ? blendDecodedRgbTiles(decodedTiles, msg.resolution, msg.resolution, 8, msg.tileOverlap)
      : decodedTiles[0].rgbData;
  const rgba = rgbTensorToRgba(fullRgb, msg.resolution, msg.resolution, '0-to-1');

  return {
    stage: msg.stage,
    usedRealModel: false,
    elapsedMs: Number((performance.now() - t0).toFixed(1)),
    peakGpuMB: synthRes.metric.peakGpuMB,
    afterTeardownGpuMB: synthRes.metric.afterTeardownGpuMB,
    tileCount: tiles.length,
    timeline: synthRes.timeline,
    outputBuffer: rgba.buffer as ArrayBuffer,
    outputWidth: msg.resolution,
    outputHeight: msg.resolution,
  };
}

self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;
  try {
    if (msg.type === 'RUN_SYNTHETIC_STAGE') {
      const res = await runSyntheticOnnxStage(msg);
      self.postMessage({ type: 'RESULT', id: msg.id, payload: res });
      return;
    }

    if (msg.type === 'RUN_SLM_DIRECTOR') {
      const res = await runSlmDirectorStage(msg);
      self.postMessage({ type: 'RESULT', id: msg.id, payload: res });
      return;
    }

    if (msg.type === 'RUN_DIFFUSION_STAGE') {
      const res = await runDiffusionPipelineStage(msg);
      self.postMessage(
        { type: 'RESULT', id: msg.id, payload: res },
        [res.outputBuffer],
      );
      return;
    }

    if (msg.type === 'CLEANUP_ALL') {
      if (state.anchorSession) {
        await state.anchorSession.release();
        state.anchorSession = null;
      }
      if (state.device) {
        state.device.destroy();
        state.device = null;
      }
      self.postMessage({ type: 'RESULT', id: msg.id, payload: { ok: true } });
    }
  } catch (err) {
    self.postMessage({
      type: 'ERROR',
      id: msg.id,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
