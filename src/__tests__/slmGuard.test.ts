import { describe, expect, it } from 'vitest';
import { sanitizeSlmExpandedPrompt } from '../engine/slmGuard';

describe('slmGuard — RLAIF anti-degeneration filter for 4-bit WebGPU SLMs', () => {
  const orig = 'alpine snow mountain reflected in crystal turquoise lake at golden sunrise, 35mm landscape photography';

  it('rejects repeated backtick degeneration from Gemma 3 270M q4f16 and preserves original prompt', () => {
    const res = sanitizeSlmExpandedPrompt(orig, '``` ``` ``` ``` ``` ``` ``` ```', true);
    expect(res.accepted).toBe(false);
    expect(res.prompt).toBe(orig);
  });

  it('rejects repeated token loops like [Expand] x12', () => {
    const res = sanitizeSlmExpandedPrompt(orig, '[Expand] [Expand] [Expand] [Expand] [Expand] [Expand]', true);
    expect(res.accepted).toBe(false);
    expect(res.prompt).toBe(orig);
  });

  it('accepts clean descriptive expanded prompts and strips Qwen3 <think> tags', () => {
    const res = sanitizeSlmExpandedPrompt(
      orig,
      '<think>planning prompt</think> Majestic snow-capped alpine mountain reflected in turquoise lake at golden sunrise, dramatic clouds, 35mm landscape photo.',
      true,
    );
    expect(res.accepted).toBe(true);
    expect(res.prompt).toContain('alpine mountain');
    expect(res.prompt).not.toContain('<think>');
  });
});
