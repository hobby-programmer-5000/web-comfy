/**
 * Pure TypeScript ONNX Protobuf (IR v9, Opset 17) generator.
 * Produces 100% spec-compliant ONNX graphs (`Y = MatMul(X, W)`) with EXTERNAL weight data
 * stored in OPFS so `onnxruntime-web` WebGPU EP can be benchmarked offline across
 * Policy A / B / C with real GPU buffer allocations and real mathematical verification.
 */

const textEncoder = new TextEncoder();

function encodeVarint(value: number | bigint): Uint8Array {
  let v = typeof value === 'bigint' ? value : BigInt(value >>> 0);
  if (typeof value === 'number' && value > 0xffffffff) {
    v = BigInt(Math.floor(value));
  }
  const bytes: number[] = [];
  while (v >= 0x80n) {
    bytes.push(Number((v & 0x7fn) | 0x80n));
    v >>= 7n;
  }
  bytes.push(Number(v));
  return new Uint8Array(bytes);
}

function concatBytes(parts: Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const p of parts) {
    out.set(p, offset);
    offset += p.byteLength;
  }
  return out;
}

function fieldVarint(fieldNum: number, value: number | bigint): Uint8Array {
  const tag = (fieldNum << 3) | 0; // wire type 0 = varint
  return concatBytes([encodeVarint(tag), encodeVarint(value)]);
}

function fieldBytes(fieldNum: number, payload: Uint8Array): Uint8Array {
  const tag = (fieldNum << 3) | 2; // wire type 2 = length-delimited
  return concatBytes([encodeVarint(tag), encodeVarint(payload.byteLength), payload]);
}

function fieldString(fieldNum: number, str: string): Uint8Array {
  return fieldBytes(fieldNum, textEncoder.encode(str));
}

function buildStringStringEntry(key: string, value: string): Uint8Array {
  return concatBytes([fieldString(1, key), fieldString(2, value)]);
}

function buildValueInfoFloat32(name: string, dims: number[]): Uint8Array {
  // TensorShapeProto.Dimension (field 1: dim_value = int64)
  const dimMsgs = dims.map((d) => fieldBytes(1, fieldVarint(1, d)));
  const shapeProto = concatBytes(dimMsgs);
  // TypeProto.Tensor: field 1 elem_type (1 = FLOAT), field 2 shape
  const tensorType = concatBytes([fieldVarint(1, 1), fieldBytes(2, shapeProto)]);
  // TypeProto: field 1 tensor_type
  const typeProto = fieldBytes(1, tensorType);
  // ValueInfoProto: field 1 name, field 2 type
  return concatBytes([fieldString(1, name), fieldBytes(2, typeProto)]);
}

function buildExternalFloat32Initializer(
  name: string,
  dims: number[],
  externalLocation: string,
  byteLength: number,
): Uint8Array {
  const parts: Uint8Array[] = [];
  // TensorProto.dims (field 1, repeated int64)
  for (const d of dims) {
    parts.push(fieldVarint(1, d));
  }
  // TensorProto.data_type (field 2, 1 = FLOAT)
  parts.push(fieldVarint(2, 1));
  // TensorProto.name (field 8)
  parts.push(fieldString(8, name));
  // TensorProto.external_data (field 13, repeated StringStringEntryProto)
  parts.push(fieldBytes(13, buildStringStringEntry('location', externalLocation)));
  parts.push(fieldBytes(13, buildStringStringEntry('offset', '0')));
  parts.push(fieldBytes(13, buildStringStringEntry('length', String(byteLength))));
  // TensorProto.data_location (field 14, 1 = EXTERNAL)
  parts.push(fieldVarint(14, 1));
  return concatBytes(parts);
}

function buildEmbeddedFloat32Initializer(name: string, dims: number[], values: Float32Array): Uint8Array {
  const parts: Uint8Array[] = [];
  for (const d of dims) {
    parts.push(fieldVarint(1, d));
  }
  parts.push(fieldVarint(2, 1)); // FLOAT
  parts.push(fieldString(8, name));
  // TensorProto.raw_data (field 9)
  const raw = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  parts.push(fieldBytes(9, raw));
  return concatBytes(parts);
}

function buildMatMulNode(inputA: string, inputB: string, outputY: string, nodeName: string): Uint8Array {
  return concatBytes([
    fieldString(1, inputA),
    fieldString(1, inputB),
    fieldString(2, outputY),
    fieldString(3, nodeName),
    fieldString(4, 'MatMul'),
  ]);
}

export interface SyntheticStageModel {
  onnxBytes: Uint8Array;
  externalDataName: string;
  externalWeightBytes: Uint8Array;
  inputDims: [number, number];
  weightDims: [number, number];
  outputDims: [number, number];
  actualWeightMB: number;
  expectedOutputSum: number;
}

/**
 * Generates a valid ONNX `Y = MatMul(X, W)` model where `W` has exact target size in MB
 * stored in an external binary shard.
 * Uses deterministic weights so output checksum can verify real WebGPU computation.
 */
export function generateSyntheticExternalOnnxStage(
  stageId: string,
  targetWeightMB: number,
): SyntheticStageModel {
  const K = 1024;
  const M = 16;
  const targetBytes = Math.max(1, Math.round(targetWeightMB)) * 1024 * 1024;
  // N rounded to multiple of 64 for optimal WebGPU workgroup alignment
  const rawN = Math.max(64, Math.floor(targetBytes / (4 * K)));
  const N = Math.max(64, Math.floor(rawN / 64) * 64);

  const numWeights = K * N;
  const externalWeightBytes = new Uint8Array(numWeights * 4);
  const f32 = new Float32Array(externalWeightBytes.buffer);

  // Fill structured low-magnitude deterministic weights: W[k, n] = ((k + n + seed) % 17 - 8) * 1e-4
  let seed = 0;
  for (let i = 0; i < stageId.length; i++) {
    seed = (seed * 31 + stageId.charCodeAt(i)) & 0xffff;
  }

  let weightSum = 0;
  for (let k = 0; k < K; k++) {
    const rowBase = k * N;
    for (let n = 0; n < N; n++) {
      const val = (((k + n + seed) % 17) - 8) * 1e-4;
      f32[rowBase + n] = val;
      weightSum += val;
    }
  }

  const externalDataName = `${stageId}.onnx.data`;
  const initW = buildExternalFloat32Initializer('W', [K, N], externalDataName, externalWeightBytes.byteLength);
  const node = buildMatMulNode('X', 'W', 'Y', `${stageId}_matmul`);
  const inputX = buildValueInfoFloat32('X', [M, K]);
  const outputY = buildValueInfoFloat32('Y', [M, N]);

  // GraphProto: field 1 node, field 2 name, field 5 initializer, field 11 input, field 12 output
  const graphProto = concatBytes([
    fieldBytes(1, node),
    fieldString(2, `webcomfy_${stageId}_graph`),
    fieldBytes(5, initW),
    fieldBytes(11, inputX),
    fieldBytes(12, outputY),
  ]);

  // OperatorSetIdProto: field 1 domain (""), field 2 version (17)
  const opsetImport = concatBytes([fieldString(1, ''), fieldVarint(2, 17)]);

  // ModelProto: field 1 ir_version (9), field 2 producer_name, field 7 graph, field 8 opset_import
  const onnxBytes = concatBytes([
    fieldVarint(1, 9),
    fieldString(2, 'WebComfy-SyntheticOnnx'),
    fieldBytes(7, graphProto),
    fieldBytes(8, opsetImport),
  ]);

  // If input X is all 1.0f (M x K), then sum(X @ W) = M * sum(W)
  const expectedOutputSum = M * weightSum;

  return {
    onnxBytes,
    externalDataName,
    externalWeightBytes,
    inputDims: [M, K],
    weightDims: [K, N],
    outputDims: [M, N],
    actualWeightMB: Number((externalWeightBytes.byteLength / (1024 * 1024)).toFixed(2)),
    expectedOutputSum,
  };
}

/**
 * Generates a tiny self-contained embedded ONNX model (no external data) used as the
 * resident "Anchor VAE" session in Policy A to reproduce ORT Web Issue #34237
 * (VRAM retention when another session remains active on the shared GPUDevice).
 */
export function generateTinyAnchorOnnx(): Uint8Array {
  const K = 64;
  const N = 64;
  const weights = new Float32Array(K * N);
  for (let i = 0; i < K; i++) {
    weights[i * N + i] = 1.0; // Identity matrix
  }
  const initW = buildEmbeddedFloat32Initializer('W_anchor', [K, N], weights);
  const node = buildMatMulNode('X', 'W_anchor', 'Y', 'anchor_matmul');
  const inputX = buildValueInfoFloat32('X', [1, K]);
  const outputY = buildValueInfoFloat32('Y', [1, N]);

  const graphProto = concatBytes([
    fieldBytes(1, node),
    fieldString(2, 'webcomfy_anchor_graph'),
    fieldBytes(5, initW),
    fieldBytes(11, inputX),
    fieldBytes(12, outputY),
  ]);
  const opsetImport = concatBytes([fieldString(1, ''), fieldVarint(2, 17)]);
  return concatBytes([
    fieldVarint(1, 9),
    fieldString(2, 'WebComfy-Anchor'),
    fieldBytes(7, graphProto),
    fieldBytes(8, opsetImport),
  ]);
}
