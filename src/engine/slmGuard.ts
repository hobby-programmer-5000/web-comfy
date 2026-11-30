/**
 * RLAIF-derived output quality & anti-degeneration guard for ultra-small 4-bit WebGPU SLMs
 * (e.g., Gemma 3 270M IT, SmolLM2 360M, Qwen3 0.6B).
 * Prevents quantized 270M-600M repetition loops (e.g., repeated ``` or [Expand]) from
 * overwriting the user's original visual subject before CLIP encoding.
 */

export interface SlmSanitizeResult {
  prompt: string;
  accepted: boolean;
  reason?: string;
}

export function sanitizeSlmExpandedPrompt(
  originalPrompt: string,
  rawModelOutput: string,
  isChatTemplate: boolean,
): SlmSanitizeResult {
  const safeOriginal = originalPrompt.trim();

  const cleaned = rawModelOutput
    .replace(/<think>[\s\S]*?<\/think>/gi, ' ')
    .replace(/```[\s\S]*?```/g, (block) => block.replace(/```[a-zA-Z]*\s*/g, ' ').replace(/```/g, ' '))
    .replace(/`+/g, ' ')
    .replace(/^(expanded\s*prompt|prompt|output|result)\s*[:\-]\s*/i, '')
    .replace(/^["'\s]+|["'\s]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();

  // Extract meaningful alphabetic words (>= 3 chars)
  const words = (cleaned.toLowerCase().match(/[a-z]{3,}/g) || []);
  const uniqueWords = new Set(words);

  if (words.length < 4 || uniqueWords.size < 4) {
    return {
      prompt: safeOriginal,
      accepted: false,
      reason: 'SLM emitted degenerate/empty tokens — preserved original prompt',
    };
  }

  const diversityRatio = uniqueWords.size / words.length;
  if (diversityRatio < 0.55) {
    return {
      prompt: safeOriginal,
      accepted: false,
      reason: `SLM repetition loop detected (unique ratio ${(diversityRatio * 100).toFixed(0)}%) — preserved original prompt`,
    };
  }

  // If original prompt has English subject keywords, ensure SLM kept at least one key term
  const origKeywords = (safeOriginal.toLowerCase().match(/[a-z]{4,}/g) || []).filter(
    (w) => !['with', 'that', 'this', 'from', 'into', 'over', 'very', 'high', 'photo'].includes(w),
  );
  if (origKeywords.length >= 2) {
    const overlap = origKeywords.some((kw) => uniqueWords.has(kw) || cleaned.toLowerCase().includes(kw));
    if (!overlap) {
      return {
        prompt: `${safeOriginal}, ${cleaned}`.slice(0, 260),
        accepted: true,
        reason: 'Merged SLM style modifiers with original subject',
      };
    }
  }

  const finalPrompt = isChatTemplate
    ? cleaned.slice(0, 260)
    : `${safeOriginal}, ${cleaned}`.slice(0, 260);

  return {
    prompt: finalPrompt,
    accepted: true,
  };
}
