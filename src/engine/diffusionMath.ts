/**
 * Diffusion math utilities for WebComfy Mobile:
 * - Deterministic Mulberry32 + Box-Muller Gaussian latent noise
 * - 1-step & few-step Euler discrete scheduler (compatible with SDXS-512-0.9 & SD-Turbo)
 * - Overlapping Tiled VAE splitter & raised-cosine feathering blender (prevents mobile 14GB VAE OOM spikes)
 * - Fast TAESD / latent RGB preview renderer
 */

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function next(): number {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function generateGaussianLatent(
  channels: number,
  latentH: number,
  latentW: number,
  seed: number,
): Float32Array {
  const rng = mulberry32(seed);
  const total = channels * latentH * latentW;
  const out = new Float32Array(total);
  for (let i = 0; i < total; i += 2) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const r = Math.sqrt(-2.0 * Math.log(u1));
    const theta = 2.0 * Math.PI * u2;
    out[i] = r * Math.cos(theta);
    if (i + 1 < total) {
      out[i + 1] = r * Math.sin(theta);
    }
  }
  return out;
}

/**
 * Generates Euler timesteps & sigmas for 1-step or few-step distilled models (SDXS / SD-Turbo).
 * Uses SD 1.5 scaled-linear beta schedule (beta_start=0.00085, beta_end=0.012, T=1000).
 */
export function buildEulerSchedule(steps: number): { timesteps: number[]; sigmas: number[] } {
  const numTrain = 1000;
  const betaStart = 0.00085;
  const betaEnd = 0.012;
  const alphasCumprod = new Float64Array(numTrain);
  let prod = 1.0;
  for (let i = 0; i < numTrain; i++) {
    const t = i / (numTrain - 1);
    const sqrtBeta = Math.sqrt(betaStart) + t * (Math.sqrt(betaEnd) - Math.sqrt(betaStart));
    const beta = sqrtBeta * sqrtBeta;
    prod *= 1.0 - beta;
    alphasCumprod[i] = prod;
  }

  const safeSteps = Math.max(1, Math.min(20, Math.round(steps)));
  const timesteps: number[] = [];
  const sigmas: number[] = [];

  for (let s = 0; s < safeSteps; s++) {
    const tIdx = safeSteps === 1
      ? numTrain - 1
      : Math.round((numTrain - 1) * (1 - s / safeSteps));
    const clamped = Math.max(0, Math.min(numTrain - 1, tIdx));
    timesteps.push(clamped);
    const ac = alphasCumprod[clamped];
    sigmas.push(Math.sqrt((1.0 - ac) / ac));
  }
  sigmas.push(0.0); // terminal sigma
  return { timesteps, sigmas };
}

/**
 * Single Euler ancestral/discrete denoising update:
 * pred_original = sample - sigma * eps_pred  (epsilon prediction)
 * next_sample = sample + (sigma_next - sigma) * (sample - pred_original) / sigma
 *             = sample + (sigma_next - sigma) * eps_pred
 */
export function stepEulerEpsilon(
  sample: Float32Array,
  epsPred: Float32Array,
  sigma: number,
  sigmaNext: number,
): Float32Array {
  const dt = sigmaNext - sigma;
  const out = new Float32Array(sample.length);
  for (let i = 0; i < sample.length; i++) {
    out[i] = sample[i] + epsPred[i] * dt;
  }
  return out;
}

export interface LatentTile {
  index: number;
  x0: number;
  y0: number;
  width: number;
  height: number;
  data: Float32Array; // NCHW [1, C, height, width]
}

/**
 * Splits an NCHW latent [1, C, H, W] into overlapping tiles so VAE decoding peak GPU buffers
 * remain strictly bounded on mobile WebGPU devices.
 */
export function splitLatentIntoTiles(
  latent: Float32Array,
  channels: number,
  latentH: number,
  latentW: number,
  tileSize: number,
  overlap: number,
): LatentTile[] {
  const safeTile = Math.max(8, Math.min(tileSize, Math.max(latentH, latentW)));
  const safeOverlap = Math.max(0, Math.min(overlap, Math.floor(safeTile / 2)));
  const stride = Math.max(1, safeTile - safeOverlap);

  const computeStarts = (total: number): number[] => {
    if (total <= safeTile) return [0];
    const starts: number[] = [];
    for (let pos = 0; pos < total; pos += stride) {
      if (pos + safeTile >= total) {
        starts.push(total - safeTile);
        break;
      }
      starts.push(pos);
    }
    return starts;
  };

  const ys = computeStarts(latentH);
  const xs = computeStarts(latentW);
  const tiles: LatentTile[] = [];
  let idx = 0;

  for (const y0 of ys) {
    const th = Math.min(safeTile, latentH - y0);
    for (const x0 of xs) {
      const tw = Math.min(safeTile, latentW - x0);
      const data = new Float32Array(channels * th * tw);
      for (let c = 0; c < channels; c++) {
        const srcPlane = c * latentH * latentW;
        const dstPlane = c * th * tw;
        for (let y = 0; y < th; y++) {
          const srcOff = srcPlane + (y0 + y) * latentW + x0;
          const dstOff = dstPlane + y * tw;
          data.set(latent.subarray(srcOff, srcOff + tw), dstOff);
        }
      }
      tiles.push({ index: idx++, x0, y0, width: tw, height: th, data });
    }
  }
  return tiles;
}

function tileAxisWeight(pos: number, length: number, hasStartNeighbor: boolean, hasEndNeighbor: boolean, feather: number): number {
  let w = 1.0;
  if (hasStartNeighbor && feather > 0 && pos < feather) {
    const t = (pos + 0.5) / feather;
    w = Math.min(w, 0.5 - 0.5 * Math.cos(Math.PI * t));
  }
  if (hasEndNeighbor && feather > 0 && pos >= length - feather) {
    const distFromEnd = length - 1 - pos;
    const t = (distFromEnd + 0.5) / feather;
    w = Math.min(w, 0.5 - 0.5 * Math.cos(Math.PI * t));
  }
  return Math.max(1e-4, w);
}

/**
 * Reconstructs full NCHW RGB image [1, 3, fullH, fullW] from decoded overlapping RGB tiles
 * using raised-cosine seam feathering.
 */
export function blendDecodedRgbTiles(
  decodedTiles: Array<{ x0: number; y0: number; width: number; height: number; rgbData: Float32Array }>,
  fullH: number,
  fullW: number,
  upscaleFactor = 8,
  latentOverlap = 8,
): Float32Array {
  const out = new Float32Array(3 * fullH * fullW);
  const weightSum = new Float32Array(fullH * fullW);
  const featherPx = Math.max(2, latentOverlap * upscaleFactor);

  for (const tile of decodedTiles) {
    const pxX0 = tile.x0 * upscaleFactor;
    const pxY0 = tile.y0 * upscaleFactor;
    const pxW = tile.width * upscaleFactor;
    const pxH = tile.height * upscaleFactor;

    const hasLeft = pxX0 > 0;
    const hasRight = pxX0 + pxW < fullW;
    const hasTop = pxY0 > 0;
    const hasBottom = pxY0 + pxH < fullH;

    const wx = new Float32Array(pxW);
    for (let x = 0; x < pxW; x++) {
      wx[x] = tileAxisWeight(x, pxW, hasLeft, hasRight, featherPx);
    }
    const wy = new Float32Array(pxH);
    for (let y = 0; y < pxH; y++) {
      wy[y] = tileAxisWeight(y, pxH, hasTop, hasBottom, featherPx);
    }

    for (let y = 0; y < pxH; y++) {
      const gy = pxY0 + y;
      if (gy >= fullH) continue;
      const wRow = wy[y];
      for (let x = 0; x < pxW; x++) {
        const gx = pxX0 + x;
        if (gx >= fullW) continue;
        const w = wRow * wx[x];
        const gIdx = gy * fullW + gx;
        weightSum[gIdx] += w;
        const tIdx = y * pxW + x;
        out[gIdx] += tile.rgbData[tIdx] * w;
        out[fullH * fullW + gIdx] += tile.rgbData[pxH * pxW + tIdx] * w;
        out[2 * fullH * fullW + gIdx] += tile.rgbData[2 * pxH * pxW + tIdx] * w;
      }
    }
  }

  const plane = fullH * fullW;
  for (let i = 0; i < plane; i++) {
    const inv = weightSum[i] > 0 ? 1.0 / weightSum[i] : 1.0;
    out[i] *= inv;
    out[plane + i] *= inv;
    out[2 * plane + i] *= inv;
  }
  return out;
}

/**
 * Converts NCHW RGB float tensor (either [-1, 1] for standard SD VAE or [0, 1] for TAESD)
 * into packed RGBA Uint8ClampedArray ready for HTMLCanvasElement / ImageData.
 */
export function rgbTensorToRgba(
  rgbNchw: Float32Array,
  height: number,
  width: number,
  range: 'minus1-to-1' | '0-to-1' = 'minus1-to-1',
): Uint8ClampedArray {
  const plane = height * width;
  const rgba = new Uint8ClampedArray(plane * 4);
  for (let i = 0; i < plane; i++) {
    let r = rgbNchw[i];
    let g = rgbNchw[plane + i];
    let b = rgbNchw[2 * plane + i];
    if (range === 'minus1-to-1') {
      r = (r + 1.0) * 0.5;
      g = (g + 1.0) * 0.5;
      b = (b + 1.0) * 0.5;
    }
    rgba[i * 4] = Math.max(0, Math.min(255, Math.round(r * 255)));
    rgba[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
    rgba[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}

/**
 * Fast approximate latent-to-RGB synthesis (used when decoding synthetic test latents
 * before Colab SDXS/TAESD ONNX weights are imported, clearly labeled in UI).
 */
export function renderPromptConditionedPreviewRgb(
  prompt: string,
  seed: number,
  height: number,
  width: number,
  latentSample: Float32Array,
  latentH: number,
  latentW: number,
): Float32Array {
  // Deterministic color palette derived from prompt hash + real latent activations
  let h = 2166136261 >>> 0;
  for (let i = 0; i < prompt.length; i++) {
    h ^= prompt.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  h ^= seed >>> 0;

  const hueA = (h & 0xff) / 255;
  const hueB = ((h >>> 8) & 0xff) / 255;
  const plane = height * width;
  const out = new Float32Array(3 * plane);
  const lPlane = latentH * latentW;

  for (let y = 0; y < height; y++) {
    const ly = Math.min(latentH - 1, Math.floor((y / height) * latentH));
    const ny = y / Math.max(1, height - 1);
    for (let x = 0; x < width; x++) {
      const lx = Math.min(latentW - 1, Math.floor((x / width) * latentW));
      const nx = x / Math.max(1, width - 1);
      const lIdx = ly * latentW + lx;

      // Standard SD latent linear preview projection weights
      const c0 = latentSample[lIdx] ?? 0;
      const c1 = latentSample[lPlane + lIdx] ?? 0;
      const c2 = latentSample[2 * lPlane + lIdx] ?? 0;
      const c3 = latentSample[3 * lPlane + lIdx] ?? 0;

      const wave = 0.5 + 0.5 * Math.sin((nx * 3.1 + hueA * 6.28) + Math.cos(ny * 2.7 + hueB * 6.28));
      const r = 0.298 * c0 + 0.187 * c1 - 0.158 * c2 - 0.184 * c3 + 0.35 + 0.45 * wave * (1 - ny * 0.4);
      const g = 0.207 * c0 + 0.286 * c1 + 0.189 * c2 - 0.271 * c3 + 0.32 + 0.35 * (1 - wave) * (0.6 + nx * 0.4);
      const b = 0.208 * c0 + 0.173 * c1 + 0.264 * c2 - 0.473 * c3 + 0.45 + 0.35 * ny;

      const idx = y * width + x;
      out[idx] = Math.max(0, Math.min(1, r));
      out[plane + idx] = Math.max(0, Math.min(1, g));
      out[2 * plane + idx] = Math.max(0, Math.min(1, b));
    }
  }
  return out;
}
