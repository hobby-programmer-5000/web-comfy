import { describe, expect, it } from 'vitest';
import {
  blendDecodedRgbTiles,
  buildEulerSchedule,
  generateGaussianLatent,
  rgbTensorToRgba,
  splitLatentIntoTiles,
  stepEulerEpsilon,
} from '../engine/diffusionMath';

describe('diffusionMath — deterministic noise, Euler schedule, and Tiled VAE reconstruction', () => {
  it('generates identical deterministic Gaussian latents for the same seed', () => {
    const a = generateGaussianLatent(4, 16, 16, 1337);
    const b = generateGaussianLatent(4, 16, 16, 1337);
    const c = generateGaussianLatent(4, 16, 16, 1338);
    expect(a.length).toBe(4 * 16 * 16);
    expect(Array.from(a)).toEqual(Array.from(b));
    expect(a[0]).not.toBe(c[0]);
  });

  it('builds valid decreasing Euler sigmas ending at 0.0', () => {
    const sched1 = buildEulerSchedule(1);
    expect(sched1.timesteps).toEqual([999]);
    expect(sched1.sigmas.length).toBe(2);
    expect(sched1.sigmas[0]).toBeGreaterThan(10);
    expect(sched1.sigmas[1]).toBe(0);

    const sched4 = buildEulerSchedule(4);
    expect(sched4.timesteps.length).toBe(4);
    for (let i = 0; i < sched4.sigmas.length - 1; i++) {
      expect(sched4.sigmas[i]).toBeGreaterThan(sched4.sigmas[i + 1]);
    }
    const next = stepEulerEpsilon(new Float32Array([2.0]), new Float32Array([0.5]), 2.0, 0.0);
    expect(next[0]).toBeCloseTo(1.0, 6);
  });

  it('reconstructs smooth RGB field with zero seam error across overlapping Tiled VAE blend', () => {
    const latentH = 64;
    const latentW = 64;
    const fullH = latentH * 8;
    const fullW = latentW * 8;
    const dummyLatent = new Float32Array(4 * latentH * latentW);
    const tiles = splitLatentIntoTiles(dummyLatent, 4, latentH, latentW, 32, 8);
    expect(tiles.length).toBe(9); // 3x3 overlapping tiles covering 64x64

    // Exact linear gradient ground truth in pixel space
    const evalGt = (c: number, y: number, x: number) =>
      c === 0 ? x / fullW : c === 1 ? y / fullH : 0.42;

    const decodedTiles = tiles.map((t) => {
      const pxH = t.height * 8;
      const pxW = t.width * 8;
      const rgbData = new Float32Array(3 * pxH * pxW);
      for (let c = 0; c < 3; c++) {
        for (let y = 0; y < pxH; y++) {
          for (let x = 0; x < pxW; x++) {
            rgbData[c * pxH * pxW + y * pxW + x] = evalGt(c, t.y0 * 8 + y, t.x0 * 8 + x);
          }
        }
      }
      return { x0: t.x0, y0: t.y0, width: t.width, height: t.height, rgbData };
    });

    const blended = blendDecodedRgbTiles(decodedTiles, fullH, fullW, 8, 8);
    let maxErr = 0;
    const plane = fullH * fullW;
    for (let c = 0; c < 3; c++) {
      for (let y = 0; y < fullH; y++) {
        for (let x = 0; x < fullW; x++) {
          const err = Math.abs(blended[c * plane + y * fullW + x] - evalGt(c, y, x));
          if (err > maxErr) maxErr = err;
        }
      }
    }
    expect(maxErr).toBeLessThan(1e-5);
  });

  it('converts [-1, 1] RGB tensors to clamped [0, 255] RGBA bytes', () => {
    const rgb = new Float32Array([-1, 1, 0, -1, 1, 0]); // 2 pixels x 3 channels
    const rgba = rgbTensorToRgba(rgb, 1, 2, 'minus1-to-1');
    expect(Array.from(rgba)).toEqual([0, 128, 255, 255, 255, 0, 128, 255]);
  });
});
