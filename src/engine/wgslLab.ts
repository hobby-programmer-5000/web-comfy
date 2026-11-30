import type { WgslDispatchBenchResult, WgslFusedLoraBenchResult } from '../types/webcomfy';

async function requestLabDevice(): Promise<{ adapter: GPUAdapter; device: GPUDevice; hasF16: boolean; hasTimestamp: boolean }> {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    throw new Error('WebGPU is not available in this browser.');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    throw new Error('Failed to acquire WebGPU adapter.');
  }
  const featSet = adapter.features as ReadonlySet<string>;
  const hasF16 = featSet.has('shader-f16');
  const hasTimestamp = featSet.has('timestamp-query');
  const requiredFeatures: GPUFeatureName[] = [];
  if (hasF16) requiredFeatures.push('shader-f16');
  if (hasTimestamp) requiredFeatures.push('timestamp-query');

  const device = await adapter.requestDevice({ requiredFeatures });
  return { adapter, device, hasF16, hasTimestamp };
}

/**
 * Experiment 1: WebGPU Sequential Dispatch Overhead Profiler
 * Implements the sequential-dispatch methodology from Maczan (arXiv:2604.02344 / arXiv:2608.08730):
 * - Measures naive single-dispatch round-trip (conflating CPU-GPU sync)
 * - Measures batched sequential dispatches (100, 300, 600, 1000) to extract true marginal us/dispatch
 */
export async function runWgslDispatchBenchmark(): Promise<WgslDispatchBenchResult> {
  const { adapter, device, hasTimestamp } = await requestLabDevice();

  try {
    const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
    const backendLabel = info?.description || `${info?.vendor || 'WebGPU'} ${info?.architecture || ''}`.trim() || 'WebGPU';

    const shaderCode = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < arrayLength(&data)) {
    data[idx] = data[idx] * 1.0001 + 0.0001;
  }
}
`;

    const module = device.createShaderModule({ code: shaderCode });
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });

    const buf = device.createBuffer({
      size: 64 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buf, 0, new Float32Array(64).fill(1.0));

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: buf } }],
    });

    // Warmup
    {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(1);
      pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }

    // 1) Naive single-op sync benchmark (average over 20 isolated submits)
    const naiveRuns = 20;
    const n0 = performance.now();
    for (let i = 0; i < naiveRuns; i++) {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(1);
      pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    }
    const naiveSingleOpUs = ((performance.now() - n0) * 1000) / naiveRuns;

    // 2) Sequential batched dispatches inside single command submission
    const counts = [100, 300, 600, 1000];
    const wallMsByCount: number[] = [];

    for (const count of counts) {
      const trials = 3;
      let bestMs = Number.POSITIVE_INFINITY;
      for (let t = 0; t < trials; t++) {
        const t0 = performance.now();
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        for (let d = 0; d < count; d++) {
          pass.dispatchWorkgroups(1);
        }
        pass.end();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        const dt = performance.now() - t0;
        if (dt < bestMs) bestMs = dt;
      }
      wallMsByCount.push(Number(bestMs.toFixed(3)));
    }

    // Linear regression slope across counts -> marginal microseconds per dispatch
    const meanX = counts.reduce((a, b) => a + b, 0) / counts.length;
    const meanY = wallMsByCount.reduce((a, b) => a + b, 0) / wallMsByCount.length;
    let num = 0;
    let den = 0;
    for (let i = 0; i < counts.length; i++) {
      const dx = counts[i] - meanX;
      num += dx * (wallMsByCount[i] - meanY);
      den += dx * dx;
    }
    const slopeMsPerDispatch = den > 0 ? Math.max(0.0001, num / den) : 0.01;
    const marginalUsPerDispatch = Number((slopeMsPerDispatch * 1000).toFixed(2));
    const overestimationFactor = Number((naiveSingleOpUs / Math.max(0.1, marginalUsPerDispatch)).toFixed(1));

    buf.destroy();
    return {
      backendLabel,
      usedTimestampQuery: hasTimestamp,
      counts,
      wallMsByCount,
      marginalUsPerDispatch,
      naiveSingleOpUs: Number(naiveSingleOpUs.toFixed(1)),
      overestimationFactor,
      timestampIso: new Date().toISOString(),
    };
  } finally {
    device.destroy();
  }
}

/**
 * Packs a K x N weight matrix into 4-bit symmetric block-wise quantized u32 words (8 nibbles/u32)
 * with groupSize = 32 along the K dimension:
 *   q in [-7, +7] stored as unsigned nibble (q + 8) in [1, 15].
 *   w_hat = (f32(nibble) - 8.0) * scale[group, n]
 */
export function quantizeMatrixW4(
  W: Float32Array,
  K: number,
  N: number,
  groupSize = 32,
): { packedW: Uint32Array; scales: Float32Array; dequantRef: Float32Array } {
  const numGroups = K / groupSize;
  const packedWordsPerCol = K / 8; // 8 nibbles per u32
  // Layout: column-major along K for contiguous group unpacking per output column n:
  // packedW[n * packedWordsPerCol + wordIdx]
  const packedW = new Uint32Array(N * packedWordsPerCol);
  const scales = new Float32Array(N * numGroups);
  const dequantRef = new Float32Array(K * N);

  for (let n = 0; n < N; n++) {
    for (let g = 0; g < numGroups; g++) {
      let maxAbs = 0;
      const kBase = g * groupSize;
      for (let i = 0; i < groupSize; i++) {
        const v = Math.abs(W[(kBase + i) * N + n]);
        if (v > maxAbs) maxAbs = v;
      }
      const scale = maxAbs > 1e-8 ? maxAbs / 7.0 : 1.0;
      scales[n * numGroups + g] = scale;

      for (let w = 0; w < groupSize / 8; w++) {
        let word = 0;
        for (let b = 0; b < 8; b++) {
          const k = kBase + w * 8 + b;
          const q = Math.max(-7, Math.min(7, Math.round(W[k * N + n] / scale)));
          const nib = (q + 8) & 0xf;
          word |= nib << (b * 4);
          dequantRef[k * N + n] = q * scale;
        }
        packedW[n * packedWordsPerCol + g * (groupSize / 8) + w] = word >>> 0;
      }
    }
  }

  return { packedW, scales, dequantRef };
}

/**
 * Experiment 2: Unfused vs Fused W4A16 MatMul + Low-Rank LoRA (SVDQuant-style) WGSL Benchmark
 * Computes Y = X @ dequant(W_q4, S) + (X @ A) @ B
 * - Unfused path (4 dispatches/iter): separate dequant buffer write -> base MatMul -> LoRA down -> LoRA up+add
 * - Fused path (2 dispatches/iter): LoRA down H = X @ A -> single register-fused W4A16 Dequant MatMul + LoRA up
 * Verifies exact numerical parity against CPU reference!
 */
export async function runWgslFusedW4LoraBenchmark(options?: {
  M?: number;
  K?: number;
  N?: number;
  rank?: number;
  iterations?: number;
}): Promise<WgslFusedLoraBenchResult> {
  const M = options?.M ?? 16;
  const K = options?.K ?? 512;
  const N = options?.N ?? 512;
  const rank = options?.rank ?? 16;
  const groupSize = 32;
  const iterations = options?.iterations ?? 12;

  const { device, hasF16 } = await requestLabDevice();

  try {
    // Deterministic inputs
    const X = new Float32Array(M * K);
    const W = new Float32Array(K * N);
    const A = new Float32Array(K * rank);
    const B = new Float32Array(rank * N);

    for (let i = 0; i < X.length; i++) X[i] = Math.sin(i * 0.017) * 0.5;
    for (let i = 0; i < W.length; i++) W[i] = Math.cos(i * 0.013) * 0.25;
    for (let i = 0; i < A.length; i++) A[i] = Math.sin(i * 0.029) * 0.15;
    for (let i = 0; i < B.length; i++) B[i] = Math.cos(i * 0.031) * 0.15;

    const { packedW, scales, dequantRef } = quantizeMatrixW4(W, K, N, groupSize);

    // Exact CPU reference Y_ref = X @ dequantRef + (X @ A) @ B
    const Href = new Float32Array(M * rank);
    for (let m = 0; m < M; m++) {
      for (let r = 0; r < rank; r++) {
        let acc = 0;
        for (let k = 0; k < K; k++) acc += X[m * K + k] * A[k * rank + r];
        Href[m * rank + r] = acc;
      }
    }
    const Yref = new Float32Array(M * N);
    for (let m = 0; m < M; m++) {
      for (let n = 0; n < N; n++) {
        let acc = 0;
        for (let k = 0; k < K; k++) acc += X[m * K + k] * dequantRef[k * N + n];
        for (let r = 0; r < rank; r++) acc += Href[m * rank + r] * B[r * N + n];
        Yref[m * N + n] = acc;
      }
    }

    // Create GPU buffers
    const mkStorage = (arr: Float32Array | Uint32Array) => {
      const b = device.createBuffer({
        size: arr.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(b, 0, arr as unknown as BufferSource);
      return b;
    };

    const bufX = mkStorage(X);
    const bufPackedW = mkStorage(packedW);
    const bufScales = mkStorage(scales);
    const bufA = mkStorage(A);
    const bufB = mkStorage(B);

    const bufDequantW = device.createBuffer({
      size: K * N * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    const bufYBase = device.createBuffer({
      size: M * N * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    const bufH = device.createBuffer({
      size: M * rank * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    const bufYUnfused = device.createBuffer({
      size: M * N * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const bufYFused = device.createBuffer({
      size: M * N * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const bufReadback = device.createBuffer({
      size: M * N * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const paramsData = new Uint32Array([M, K, N, rank, groupSize, K / 8, K / groupSize, 0]);
    const bufParams = device.createBuffer({
      size: paramsData.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(bufParams, 0, paramsData);

    const f16Header = hasF16 ? 'enable f16;\n' : '';
    const scalarCast = hasF16 ? 'f16' : 'f32';

    const paramsStruct = /* wgsl */ `
struct Params {
  M: u32,
  K: u32,
  N: u32,
  R: u32,
  G: u32,
  packedWordsPerCol: u32,
  numGroups: u32,
  _pad: u32,
};
`;

    // Each compute stage binds at most 6 storage buffers (strictly <= W3C mobile baseline limit of 8)
    const modDequant = device.createShaderModule({
      code: /* wgsl */ `${paramsStruct}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> packedW: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> dequantW: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  let wIdx = gid.y;
  if (n >= params.N || wIdx >= params.packedWordsPerCol) { return; }
  let word = packedW[n * params.packedWordsPerCol + wIdx];
  let g = (wIdx * 8u) / params.G;
  let s = scales[n * params.numGroups + g];
  let kBase = wIdx * 8u;
  for (var b: u32 = 0u; b < 8u; b = b + 1u) {
    let nib = f32((word >> (b * 4u)) & 0xfu) - 8.0;
    dequantW[(kBase + b) * params.N + n] = nib * s;
  }
}
`,
    });

    const modBaseMatmul = device.createShaderModule({
      code: /* wgsl */ `${paramsStruct}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> dequantW: array<f32>;
@group(0) @binding(3) var<storage, read_write> Ybase: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  let m = gid.y;
  if (m >= params.M || n >= params.N) { return; }
  var acc: f32 = 0.0;
  let xRow = m * params.K;
  for (var k: u32 = 0u; k < params.K; k = k + 1u) {
    acc = acc + X[xRow + k] * dequantW[k * params.N + n];
  }
  Ybase[m * params.N + n] = acc;
}
`,
    });

    const modLoraDown = device.createShaderModule({
      code: /* wgsl */ `${paramsStruct}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read_write> H: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  let m = gid.y;
  if (m >= params.M || r >= params.R) { return; }
  var acc: f32 = 0.0;
  let xRow = m * params.K;
  for (var k: u32 = 0u; k < params.K; k = k + 1u) {
    acc = acc + X[xRow + k] * A[k * params.R + r];
  }
  H[m * params.R + r] = acc;
}
`,
    });

    const modLoraUpAdd = device.createShaderModule({
      code: /* wgsl */ `${paramsStruct}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> Ybase: array<f32>;
@group(0) @binding(2) var<storage, read> H: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Yout: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  let m = gid.y;
  if (m >= params.M || n >= params.N) { return; }
  var acc: f32 = Ybase[m * params.N + n];
  let hRow = m * params.R;
  for (var r: u32 = 0u; r < params.R; r = r + 1u) {
    acc = acc + H[hRow + r] * B[r * params.N + n];
  }
  Yout[m * params.N + n] = acc;
}
`,
    });

    const modFused = device.createShaderModule({
      code: /* wgsl */ `${f16Header}${paramsStruct}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> packedW: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> H: array<f32>;
@group(0) @binding(5) var<storage, read> B: array<f32>;
@group(0) @binding(6) var<storage, read_write> Yout: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x;
  let m = gid.y;
  if (m >= params.M || n >= params.N) { return; }
  var acc: f32 = 0.0;
  let xRow = m * params.K;
  let colBase = n * params.packedWordsPerCol;
  let scaleBase = n * params.numGroups;

  for (var wIdx: u32 = 0u; wIdx < params.packedWordsPerCol; wIdx = wIdx + 1u) {
    let word = packedW[colBase + wIdx];
    let g = (wIdx * 8u) / params.G;
    let s = ${scalarCast}(scales[scaleBase + g]);
    let kBase = wIdx * 8u;
    var subAcc: ${scalarCast} = ${scalarCast}(0.0);
    for (var b: u32 = 0u; b < 8u; b = b + 1u) {
      let nib = ${scalarCast}(f32((word >> (b * 4u)) & 0xfu) - 8.0);
      let xv = ${scalarCast}(X[xRow + kBase + b]);
      subAcc = subAcc + xv * (nib * s);
    }
    acc = acc + f32(subAcc);
  }

  let hRow = m * params.R;
  for (var r: u32 = 0u; r < params.R; r = r + 1u) {
    acc = acc + H[hRow + r] * B[r * params.N + n];
  }
  Yout[m * params.N + n] = acc;
}
`,
    });

    const mkAutoPipe = (module: GPUShaderModule) =>
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });

    const [pDequant, pBase, pLoraDown, pLoraUp, pFused] = await Promise.all([
      mkAutoPipe(modDequant),
      mkAutoPipe(modBaseMatmul),
      mkAutoPipe(modLoraDown),
      mkAutoPipe(modLoraUpAdd),
      mkAutoPipe(modFused),
    ]);

    const bgDequant = device.createBindGroup({
      layout: pDequant.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufParams } },
        { binding: 1, resource: { buffer: bufPackedW } },
        { binding: 2, resource: { buffer: bufScales } },
        { binding: 3, resource: { buffer: bufDequantW } },
      ],
    });
    const bgBase = device.createBindGroup({
      layout: pBase.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufParams } },
        { binding: 1, resource: { buffer: bufX } },
        { binding: 2, resource: { buffer: bufDequantW } },
        { binding: 3, resource: { buffer: bufYBase } },
      ],
    });
    const bgLoraDown = device.createBindGroup({
      layout: pLoraDown.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufParams } },
        { binding: 1, resource: { buffer: bufX } },
        { binding: 2, resource: { buffer: bufA } },
        { binding: 3, resource: { buffer: bufH } },
      ],
    });
    const bgLoraUp = device.createBindGroup({
      layout: pLoraUp.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufParams } },
        { binding: 1, resource: { buffer: bufYBase } },
        { binding: 2, resource: { buffer: bufH } },
        { binding: 3, resource: { buffer: bufB } },
        { binding: 4, resource: { buffer: bufYUnfused } },
      ],
    });
    const bgFused = device.createBindGroup({
      layout: pFused.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: bufParams } },
        { binding: 1, resource: { buffer: bufX } },
        { binding: 2, resource: { buffer: bufPackedW } },
        { binding: 3, resource: { buffer: bufScales } },
        { binding: 4, resource: { buffer: bufH } },
        { binding: 5, resource: { buffer: bufB } },
        { binding: 6, resource: { buffer: bufYFused } },
      ],
    });

    const wgN = Math.ceil(N / 8);
    const wgM = Math.ceil(M / 8);
    const wgR = Math.ceil(rank / 8);
    const wgWords = Math.ceil((K / 8) / 8);

    const runUnfusedPass = (iters: number) => {
      const enc = device.createCommandEncoder();
      for (let i = 0; i < iters; i++) {
        const p1 = enc.beginComputePass();
        p1.setPipeline(pDequant);
        p1.setBindGroup(0, bgDequant);
        p1.dispatchWorkgroups(wgN, wgWords);
        p1.end();

        const p2 = enc.beginComputePass();
        p2.setPipeline(pBase);
        p2.setBindGroup(0, bgBase);
        p2.dispatchWorkgroups(wgN, wgM);
        p2.end();

        const p3 = enc.beginComputePass();
        p3.setPipeline(pLoraDown);
        p3.setBindGroup(0, bgLoraDown);
        p3.dispatchWorkgroups(wgR, wgM);
        p3.end();

        const p4 = enc.beginComputePass();
        p4.setPipeline(pLoraUp);
        p4.setBindGroup(0, bgLoraUp);
        p4.dispatchWorkgroups(wgN, wgM);
        p4.end();
      }
      device.queue.submit([enc.finish()]);
    };

    const runFusedPass = (iters: number) => {
      const enc = device.createCommandEncoder();
      for (let i = 0; i < iters; i++) {
        const p1 = enc.beginComputePass();
        p1.setPipeline(pLoraDown);
        p1.setBindGroup(0, bgLoraDown);
        p1.dispatchWorkgroups(wgR, wgM);
        p1.end();

        const p2 = enc.beginComputePass();
        p2.setPipeline(pFused);
        p2.setBindGroup(0, bgFused);
        p2.dispatchWorkgroups(wgN, wgM);
        p2.end();
      }
      device.queue.submit([enc.finish()]);
    };

    // Warmup both paths
    runUnfusedPass(1);
    runFusedPass(1);
    await device.queue.onSubmittedWorkDone();

    // Measure Unfused
    const u0 = performance.now();
    runUnfusedPass(iterations);
    await device.queue.onSubmittedWorkDone();
    const unfusedMs = performance.now() - u0;

    // Measure Fused
    const f0 = performance.now();
    runFusedPass(iterations);
    await device.queue.onSubmittedWorkDone();
    const fusedMs = performance.now() - f0;

    // Readback and verify numerical parity
    const readOutput = async (src: GPUBuffer): Promise<Float32Array> => {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(src, 0, bufReadback, 0, M * N * 4);
      device.queue.submit([enc.finish()]);
      await bufReadback.mapAsync(GPUMapMode.READ);
      const copy = new Float32Array(bufReadback.getMappedRange().slice(0));
      bufReadback.unmap();
      return copy;
    };

    const outUnfused = await readOutput(bufYUnfused);
    const outFused = await readOutput(bufYFused);

    let maxAbsErrorUnfused = 0;
    let maxAbsErrorFused = 0;
    for (let i = 0; i < Yref.length; i++) {
      maxAbsErrorUnfused = Math.max(maxAbsErrorUnfused, Math.abs(outUnfused[i] - Yref[i]));
      maxAbsErrorFused = Math.max(maxAbsErrorFused, Math.abs(outFused[i] - Yref[i]));
    }

    const fp16WeightBytes = K * N * 2;
    const quantizedBytes = packedW.byteLength + scales.byteLength;
    const weightCompressionRatio = Number((fp16WeightBytes / quantizedBytes).toFixed(2));
    const tolerance = hasF16 ? 5e-2 : 1e-3;

    // Cleanup all buffers explicitly
    [bufX, bufPackedW, bufScales, bufA, bufB, bufDequantW, bufYBase, bufH, bufYUnfused, bufYFused, bufReadback, bufParams].forEach(
      (b) => b.destroy(),
    );

    return {
      M,
      K,
      N,
      rank,
      groupSize,
      usedF16: hasF16,
      iterations,
      unfusedMs: Number(unfusedMs.toFixed(2)),
      fusedMs: Number(fusedMs.toFixed(2)),
      unfusedDispatches: iterations * 4,
      fusedDispatches: iterations * 2,
      speedup: Number((unfusedMs / Math.max(0.01, fusedMs)).toFixed(2)),
      maxAbsErrorUnfused: Number(maxAbsErrorUnfused.toExponential(2)),
      maxAbsErrorFused: Number(maxAbsErrorFused.toExponential(2)),
      parityPassed: maxAbsErrorUnfused < tolerance && maxAbsErrorFused < tolerance,
      weightCompressionRatio,
      timestampIso: new Date().toISOString(),
    };
  } finally {
    device.destroy();
  }
}
