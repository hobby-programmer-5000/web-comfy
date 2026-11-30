import { describe, expect, it } from 'vitest';
import { generateSyntheticExternalOnnxStage, generateTinyAnchorOnnx } from '../engine/syntheticOnnx';
import { quantizeMatrixW4 } from '../engine/wgslLab';

describe('syntheticOnnx & W4 quantization', () => {
  it('generates valid external-data ONNX stage with accurate byte size and expected checksum', () => {
    const model = generateSyntheticExternalOnnxStage('test_stage', 4);
    expect(model.onnxBytes.byteLength).toBeGreaterThan(80);
    expect(model.onnxBytes.byteLength).toBeLessThan(4096); // Header only; weights externalized
    expect(model.externalDataName).toBe('test_stage.onnx.data');
    expect(model.externalWeightBytes.byteLength).toBe(4 * 1024 * 1024);
    expect(model.actualWeightMB).toBe(4);
    expect(model.weightDims[0]).toBe(1024);
    expect(model.weightDims[1] % 64).toBe(0);

    // Verify expectedOutputSum matches M * sum(W)
    const f32 = new Float32Array(model.externalWeightBytes.buffer);
    let manualSum = 0;
    for (let i = 0; i < f32.length; i++) manualSum += f32[i];
    expect(model.expectedOutputSum).toBeCloseTo(16 * manualSum, 4);
  });

  it('generates tiny embedded anchor ONNX model', () => {
    const bytes = generateTinyAnchorOnnx();
    // 64*64 float32 = 16384 bytes + protobuf header
    expect(bytes.byteLength).toBeGreaterThan(16384);
    expect(bytes.byteLength).toBeLessThan(18000);
  });

  it('quantizeMatrixW4 compresses 4x vs FP16 data and reconstructs bounded quantization error', () => {
    const K = 128;
    const N = 64;
    const W = new Float32Array(K * N);
    for (let i = 0; i < W.length; i++) {
      W[i] = Math.sin(i * 0.05) * 0.7;
    }
    const { packedW, scales, dequantRef } = quantizeMatrixW4(W, K, N, 32);
    expect(packedW.length).toBe((K / 8) * N);
    expect(scales.length).toBe((K / 32) * N);

    let maxErr = 0;
    for (let i = 0; i < W.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(W[i] - dequantRef[i]));
    }
    // Max step for symmetric 4-bit [-7, 7] over [-0.7, 0.7] is 0.05
    expect(maxErr).toBeLessThan(0.06);
  });
});
