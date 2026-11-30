import { describe, expect, it, vi } from 'vitest';
import { createVramLedger, estimateTextureBytes, instrumentGpuDevice } from '../engine/vramProxy';

describe('vramProxy ledger & GPUDevice instrumentation', () => {
  it('tracks buffer allocations, peak bytes, unreleased residual, and destroy reclamation', () => {
    const ledger = createVramLedger();

    const makeMockDevice = () => {
      const destroyDevice = vi.fn();
      const device = {
        createBuffer: vi.fn((desc: GPUBufferDescriptor) => ({
          size: desc.size,
          destroy: vi.fn(),
        })),
        createTexture: vi.fn(() => ({
          destroy: vi.fn(),
        })),
        destroy: destroyDevice,
      } as unknown as GPUDevice;
      return { device, destroyDevice };
    };

    const { device } = makeMockDevice();
    instrumentGpuDevice(device, ledger);

    const b1 = device.createBuffer({ size: 16 * 1024 * 1024, usage: 0, label: 'weights-1' });
    const b2 = device.createBuffer({ size: 32 * 1024 * 1024, usage: 0, label: 'weights-2' });
    expect(ledger.getSnapshot().activeMB).toBe(48);
    expect(ledger.getSnapshot().peakMB).toBe(48);

    // Destroy only b1 -> b2 remains unreleased (mimicking #34237 retention)
    b1.destroy();
    const afterRelease = ledger.makeSample(120, 's1', 'after-release', 64, true);
    expect(afterRelease.activeGpuMB).toBe(32);
    expect(afterRelease.unreleasedGpuMB).toBe(32);
    expect(afterRelease.peakGpuMB).toBe(48);

    // Double destroy is safe and idempotent
    b1.destroy();
    expect(ledger.getSnapshot().activeMB).toBe(32);

    // device.destroy() clears all remaining buffers immediately
    device.destroy();
    expect(ledger.getSnapshot().activeMB).toBe(0);
    expect(ledger.getSnapshot().bufferCount).toBe(0);
    expect(ledger.getSnapshot().deviceDestroyed).toBe(true);
    void b2;
  });

  it('estimates texture byte footprints accurately across formats', () => {
    const rgba8 = estimateTextureBytes({
      size: [512, 512, 1],
      format: 'rgba8unorm',
      usage: 0,
    });
    expect(rgba8).toBe(512 * 512 * 4);

    const rgba16f = estimateTextureBytes({
      size: { width: 256, height: 256, depthOrArrayLayers: 1 },
      format: 'rgba16float',
      usage: 0,
    });
    expect(rgba16f).toBe(256 * 256 * 8);
  });
});
