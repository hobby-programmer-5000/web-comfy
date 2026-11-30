export type MemoryPolicy = 'A' | 'B' | 'C';

export type VaeDecodeMode = 'taesd' | 'tiled-vae' | 'full-vae';

export type DagNodeId = 'slm_director' | 'clip_encode' | 'ksampler_denoiser' | 'vae_decode';

export interface HardwareProfile {
  hasWebGPU: boolean;
  userAgent: string;
  platformLabel: string;
  isMobile: boolean;
  isIOS: boolean;
  isAndroid: boolean;
  isSafari: boolean;
  crossOriginIsolated: boolean;
  hasMeasureUAMemory: boolean;
  deviceMemoryGB: number | null;
  hardwareConcurrency: number;
  adapterInfo: {
    vendor: string;
    architecture: string;
    device: string;
    description: string;
  };
  features: {
    shaderF16: boolean;
    subgroups: boolean;
    subgroupsF16: boolean;
    timestampQuery: boolean;
  };
  limits: {
    maxBufferSize: number;
    maxStorageBufferBindingSize: number;
    maxComputeWorkgroupStorageSize: number;
    maxComputeInvocationsPerWorkgroup: number;
    maxComputeWorkgroupSizeX: number;
  };
  opfs: {
    supported: boolean;
    syncAccessHandleSupported: boolean;
    quotaBytes: number | null;
    usageBytes: number | null;
    writeMBps: number | null;
    readMBps: number | null;
  };
  mobileBudget: {
    safeChunkMB: number;
    recommendedStagePeakMB: number;
    riskTier: 'low' | 'moderate' | 'tight-mobile';
    summary: string;
  };
}

export interface VramTelemetrySample {
  tMs: number;
  stageId: string;
  event: string;
  activeGpuMB: number;
  peakGpuMB: number;
  unreleasedGpuMB: number;
  jsHeapMB: number | null;
  bufferCount: number;
}

export interface StageMetric {
  stageId: string;
  stageName: string;
  weightMB: number;
  opfsReadMs: number;
  sessionInitMs: number;
  inferenceMs: number;
  teardownMs: number;
  totalMs: number;
  peakGpuMB: number;
  afterReleaseGpuMB: number;
  afterTeardownGpuMB: number;
  jsHeapMB: number | null;
  checksum: number;
  cacheHit: boolean;
  workerRecycled: boolean;
  status: 'ok' | 'error';
  error?: string;
}

export interface PolicyBenchmarkConfig {
  stagesCount: number;
  weightMBPerStage: number;
  iterations: number;
  chunkSizeMB: number;
  cooldownMs: number;
  keepAnchorSessionInPolicyA: boolean;
}

export interface PolicyBenchmarkReport {
  policy: MemoryPolicy;
  policyLabel: string;
  config: PolicyBenchmarkConfig;
  backendUsed: 'webgpu' | 'wasm';
  peakGpuMB: number;
  endResidualGpuMB: number;
  peakJsHeapMB: number | null;
  endJsHeapMB: number | null;
  totalTimeMs: number;
  totalOpfsReadMs: number;
  totalTeardownMs: number;
  oomOccurred: boolean;
  errorMessage?: string;
  stages: StageMetric[];
  timeline: VramTelemetrySample[];
  timestampIso: string;
}

export interface WgslDispatchBenchResult {
  backendLabel: string;
  usedTimestampQuery: boolean;
  counts: number[];
  wallMsByCount: number[];
  marginalUsPerDispatch: number;
  naiveSingleOpUs: number;
  overestimationFactor: number;
  timestampIso: string;
}

export interface WgslFusedLoraBenchResult {
  M: number;
  K: number;
  N: number;
  rank: number;
  groupSize: number;
  usedF16: boolean;
  iterations: number;
  unfusedMs: number;
  fusedMs: number;
  unfusedDispatches: number;
  fusedDispatches: number;
  speedup: number;
  maxAbsErrorUnfused: number;
  maxAbsErrorFused: number;
  parityPassed: boolean;
  weightCompressionRatio: number;
  timestampIso: string;
}

export interface OpfsFileEntry {
  name: string;
  sizeBytes: number;
  lastModified: number;
}

export interface ModelStageSpec {
  id: DagNodeId;
  title: string;
  fileName: string;
  externalDataFiles?: string[];
  approxMB: number;
  quantization: string;
  sourceRepo: string;
}

export interface WebComfyManifest {
  version: string;
  modelName: string;
  backbone: 'sdxs-512-0.9' | 'sd-turbo';
  resolution: number;
  defaultSteps: number;
  maxShardMB: number;
  stages: {
    clip: { onnx: string; externalData: string[]; tokenizerUrl?: string };
    unet: { onnx: string; externalData: string[] };
    taesd: { onnx: string; externalData: string[] };
    fullVae?: { onnx: string; externalData: string[] };
  };
}

export interface DagRunConfig {
  prompt: string;
  negativePrompt: string;
  enableSlmDirector: boolean;
  slmModelId: string;
  diffusionBackbone: 'sdxs-512-0.9' | 'sd-turbo';
  steps: number;
  seed: number;
  resolution: number;
  vaeMode: VaeDecodeMode;
  tileSize: number;
  tileOverlap: number;
  policy: MemoryPolicy;
  cooldownMs: number;
  remoteManifestBaseUrl: string;
}

export interface DagNodeStatus {
  id: DagNodeId;
  label: string;
  state: 'idle' | 'queued' | 'loading' | 'running' | 'cached' | 'done' | 'error';
  detail: string;
  elapsedMs: number;
  peakGpuMB: number;
  afterTeardownGpuMB: number;
  cacheKey: string;
}

export interface DagRunSummary {
  runId: string;
  mode: 'real-onnx' | 'real-slm-plus-synthetic-onnx';
  expandedPrompt: string;
  imageDataUrl: string | null;
  width: number;
  height: number;
  totalMs: number;
  peakGpuMB: number;
  endResidualGpuMB: number;
  nodes: DagNodeStatus[];
  timeline: VramTelemetrySample[];
  tileCount: number;
  note: string;
}
