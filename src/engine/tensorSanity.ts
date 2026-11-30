export interface TensorStats {
  count: number;
  nonFinite: number;
  mean: number;
  std: number;
  absMax: number;
}

export function computeTensorStats(data: Float32Array): TensorStats {
  const count = data.length;
  if (count === 0) {
    return { count: 0, nonFinite: 0, mean: 0, std: 0, absMax: 0 };
  }
  let nonFinite = 0;
  let sum = 0;
  let sumSq = 0;
  let absMax = 0;
  let valid = 0;

  for (let i = 0; i < count; i++) {
    const v = data[i];
    if (!Number.isFinite(v)) {
      nonFinite += 1;
      continue;
    }
    valid += 1;
    sum += v;
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > absMax) absMax = a;
  }

  if (valid === 0) {
    return { count, nonFinite, mean: NaN, std: NaN, absMax: Infinity };
  }
  const mean = sum / valid;
  const variance = Math.max(0, sumSq / valid - mean * mean);
  return {
    count,
    nonFinite,
    mean: Number(mean.toFixed(4)),
    std: Number(Math.sqrt(variance).toFixed(4)),
    absMax: Number(absMax.toFixed(4)),
  };
}

export interface SanityCheckResult {
  ok: boolean;
  stats: TensorStats;
  reason?: string;
}

/**
 * Prompt-invariant BOS (`<|startoftext|> = 49406`) reference prefix for SDXS-512-0.9 OpenCLIP-ViT-H (`[1, 77, 1024]`).
 * Because CLIP uses causal self-attention (`Trilu`), token 0's output depends ONLY on token 49406 across all prompts.
 * Checking cosine similarity catches LayerNorm-masked mobile WebGPU `MatMulNBits` corruption (e.g. Qualcomm Adreno-7xx),
 * where corrupted embeddings still have normal `std ≈ 1.0` after `final_layer_norm` yet destroy prompt semantics.
 */
export const SDXS_CLIP_BOS_REF_16 = new Float32Array([
  -0.3635, -0.4341, -0.0443, -0.1871,
   0.1625, -0.2450, -0.2058,  0.0020,
  -0.3438,  0.1997, -0.0504, -0.3518,
  -0.0650,  0.0250, -0.2822,  0.0403,
]);

function cosineSimilarityPrefix(actual: Float32Array, ref: Float32Array): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < ref.length; i++) {
    const a = actual[i];
    const b = ref[i];
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }
  const denom = Math.sqrt(normA * normB);
  return denom > 1e-8 ? dot / denom : 0;
}

/**
 * Validates CLIP embedding tensor (`[1, 77, 1024]`).
 * Reference SDXS-512-0.9 q4f16 CLIP: std ≈ 0.8–1.5, absMax ≈ 8–30, BOS[:16] cosine ≈ 1.000.
 */
export function checkClipEmbeddingSanity(emb: Float32Array): SanityCheckResult {
  const stats = computeTensorStats(emb);
  if (stats.nonFinite > 0) {
    return { ok: false, stats, reason: `NUMERICAL_CORRUPTION: CLIP emitted ${stats.nonFinite} NaN/Inf values` };
  }
  if (stats.std < 0.1 || stats.std > 12 || stats.absMax > 200) {
    return {
      ok: false,
      stats,
      reason: `NUMERICAL_CORRUPTION: CLIP tensor out-of-range (std=${stats.std}, absMax=${stats.absMax})`,
    };
  }
  if (emb.length === 77 * 1024) {
    const bosCos = cosineSimilarityPrefix(emb, SDXS_CLIP_BOS_REF_16);
    if (bosCos < 0.9) {
      return {
        ok: false,
        stats,
        reason: `NUMERICAL_CORRUPTION: CLIP MatMulNBits BOS fingerprint mismatch (cos=${bosCos.toFixed(3)} < 0.90)`,
      };
    }
  }
  return { ok: true, stats };
}

/**
 * Validates denoised 1-step SDXS latent (`[1, 4, H, W]`) after Euler step.
 * Input noise has initSigma ≈ 14.615; valid UNet denoising cancels >95% of noise so denoised std ≈ 0.35–2.2.
 * Corrupted mobile WebGPU shaders (e.g. Adreno subgroups/f16 MatMulNBits) fail to cancel noise -> std > 4.5 or NaN.
 */
export function checkDenoisedLatentSanity(denoised: Float32Array): SanityCheckResult {
  const stats = computeTensorStats(denoised);
  if (stats.nonFinite > 0) {
    return { ok: false, stats, reason: `NUMERICAL_CORRUPTION: UNet emitted ${stats.nonFinite} NaN/Inf values` };
  }
  if (stats.std < 0.1 || stats.std > 3.5 || stats.absMax > 35) {
    return {
      ok: false,
      stats,
      reason: `NUMERICAL_CORRUPTION: UNet failed to denoise latent (std=${stats.std}, absMax=${stats.absMax}; expected std≈0.5–2.0)`,
    };
  }
  return { ok: true, stats };
}

/**
 * Validates AutoencoderTiny / VAE RGB output tensor (range [-1, 1]).
 */
export function checkVaeRgbSanity(rgb: Float32Array): SanityCheckResult {
  const stats = computeTensorStats(rgb);
  if (stats.nonFinite > 0) {
    return { ok: false, stats, reason: `NUMERICAL_CORRUPTION: VAE emitted ${stats.nonFinite} NaN/Inf values` };
  }
  if (stats.std < 0.02 || stats.std > 2.5 || stats.absMax > 10) {
    return {
      ok: false,
      stats,
      reason: `NUMERICAL_CORRUPTION: VAE output out-of-range (std=${stats.std}, absMax=${stats.absMax})`,
    };
  }
  return { ok: true, stats };
}
