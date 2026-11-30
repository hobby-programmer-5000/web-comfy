import { describe, expect, it } from 'vitest';
import { computeDagCacheKeys, matchOpfsStageFiles } from '../engine/dagScheduler';
import { CLIP_BOS_TOKEN, CLIP_EOS_TOKEN, CLIP_MAX_LENGTH, encodePromptToClipIds } from '../engine/clipTokenizer';
import type { DagRunConfig } from '../types/webcomfy';

const baseConfig: DagRunConfig = {
  prompt: 'neon seoul rain',
  negativePrompt: 'blurry',
  enableSlmDirector: true,
  slmModelId: 'onnx-community/gemma-3-270m-it-ONNX',
  diffusionBackbone: 'sdxs-512-0.9',
  steps: 1,
  seed: 42,
  resolution: 512,
  vaeMode: 'taesd',
  tileSize: 32,
  tileOverlap: 8,
  policy: 'C',
  cooldownMs: 40,
  remoteManifestBaseUrl: '',
};

describe('dagScheduler caching invariants & CLIP tokenizer', () => {
  it('preserves upstream SLM & CLIP cache keys when only seed changes', () => {
    const k1 = computeDagCacheKeys(baseConfig);
    const k2 = computeDagCacheKeys({ ...baseConfig, seed: 999 });

    expect(k2.slm_director).toBe(k1.slm_director);
    expect(k2.clip_encode).toBe(k1.clip_encode);
    expect(k2.ksampler_denoiser).not.toBe(k1.ksampler_denoiser);
    expect(k2.vae_decode).not.toBe(k1.vae_decode);
  });

  it('preserves SLM, CLIP, and UNet cache keys when switching TAESD <-> Tiled VAE', () => {
    const k1 = computeDagCacheKeys(baseConfig);
    const k2 = computeDagCacheKeys({ ...baseConfig, vaeMode: 'tiled-vae' });

    expect(k2.slm_director).toBe(k1.slm_director);
    expect(k2.clip_encode).toBe(k1.clip_encode);
    expect(k2.ksampler_denoiser).toBe(k1.ksampler_denoiser);
    expect(k2.vae_decode).not.toBe(k1.vae_decode);
  });

  it('invalidates all downstream keys when prompt changes', () => {
    const k1 = computeDagCacheKeys(baseConfig);
    const k2 = computeDagCacheKeys({ ...baseConfig, prompt: 'alpine sunrise lake' });

    expect(k2.slm_director).not.toBe(k1.slm_director);
    expect(k2.clip_encode).not.toBe(k1.clip_encode);
    expect(k2.ksampler_denoiser).not.toBe(k1.ksampler_denoiser);
    expect(k2.vae_decode).not.toBe(k1.vae_decode);
  });

  it('encodes prompt into fixed 77-token BOS/EOS CLIP sequence', () => {
    const ids = encodePromptToClipIds('cyberpunk city lights');
    expect(ids.length).toBe(CLIP_MAX_LENGTH);
    expect(Number(ids[0])).toBe(CLIP_BOS_TOKEN);
    expect(Number(ids[4])).toBe(CLIP_EOS_TOKEN);
    expect(Number(ids[76])).toBe(CLIP_EOS_TOKEN);
  });

  it('ignores synthetic bench_* OPFS shards when matching real Colab-exported ONNX models', () => {
    const names = [
      'bench_dag_clip_16mb.onnx',
      'bench_dag_clip_16mb.onnx.data',
      'bench_dag_unet_32mb.onnx',
      'unet_denoiser.onnx',
      'unet_denoiser.onnx.data',
    ];
    expect(matchOpfsStageFiles(names, 'clip').onnx).toBeUndefined();
    expect(matchOpfsStageFiles(names, 'unet')).toEqual({
      onnx: 'unet_denoiser.onnx',
      externals: ['unet_denoiser.onnx.data'],
    });
  });
});
