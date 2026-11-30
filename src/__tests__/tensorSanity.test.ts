import { describe, expect, it } from 'vitest';
import {
  checkClipEmbeddingSanity,
  checkDenoisedLatentSanity,
  checkVaeRgbSanity,
  SDXS_CLIP_BOS_REF_16,
} from '../engine/tensorSanity';

describe('tensorSanity (mobile WebGPU numerical corruption guard)', () => {
  it('accepts reference-range CLIP (matching BOS fingerprint), denoised UNet latent, and VAE RGB tensors', () => {
    const clip = new Float32Array(77 * 1024);
    for (let i = 0; i < clip.length; i++) clip[i] = Math.sin(i * 0.3) * 1.1;
    clip.set(SDXS_CLIP_BOS_REF_16, 0);
    expect(checkClipEmbeddingSanity(clip).ok).toBe(true);

    const lat = new Float32Array(1024);
    for (let i = 0; i < lat.length; i++) lat[i] = Math.cos(i * 0.7) * 0.8;
    expect(checkDenoisedLatentSanity(lat).ok).toBe(true);

    const rgb = new Float32Array(1024);
    for (let i = 0; i < rgb.length; i++) rgb[i] = Math.sin(i * 0.2) * 0.65;
    expect(checkVaeRgbSanity(rgb).ok).toBe(true);
  });

  it('catches LayerNorm-masked Adreno CLIP MatMulNBits corruption (normal std but wrong BOS fingerprint)', () => {
    const garbledClip = new Float32Array(77 * 1024);
    for (let i = 0; i < garbledClip.length; i++) garbledClip[i] = Math.cos(i * 0.5) * 1.0;
    const res = checkClipEmbeddingSanity(garbledClip);
    expect(res.ok).toBe(false);
    expect(res.reason).toContain('BOS fingerprint mismatch');
  });

  it('flags un-denoised high-variance Adreno WebGPU UNet latent (std ~ 14.6) and NaN outputs', () => {
    const undenoised = new Float32Array(1024);
    for (let i = 0; i < undenoised.length; i++) undenoised[i] = (i % 2 === 0 ? 1 : -1) * 14.6;
    const res = checkDenoisedLatentSanity(undenoised);
    expect(res.ok).toBe(false);
    expect(res.reason).toContain('NUMERICAL_CORRUPTION');

    const nanClip = new Float32Array([0.5, -0.3, NaN, 1.1]);
    const clipRes = checkClipEmbeddingSanity(nanClip);
    expect(clipRes.ok).toBe(false);
    expect(clipRes.reason).toContain('NaN/Inf');
  });
});
