/**
 * Exact CLIP BPE tokenizer for WebComfy Stage 2.
 * Supports loading Hugging Face CLIP `clip_tokenizer.json` (vocab + BPE merges + exact BOS/EOS/PAD IDs
 * for both SD 1.5 CLIP and SD 2.x / SDXS-512-0.9 OpenCLIP), with a deterministic offline fallback.
 */

export const CLIP_MAX_LENGTH = 77;
export const CLIP_BOS_TOKEN = 49406;
export const CLIP_EOS_TOKEN = 49407;

export interface ClipTokenizerData {
  vocab: Record<string, number>;
  merges: Array<[string, string]>;
  bosTokenId?: number;
  eosTokenId?: number;
  padTokenId?: number;
  maxLength?: number;
}

const bpeRankCache = new WeakMap<ClipTokenizerData, Map<string, number>>();

function getBpeRanks(data: ClipTokenizerData): Map<string, number> {
  let ranks = bpeRankCache.get(data);
  if (!ranks) {
    ranks = new Map<string, number>();
    for (let i = 0; i < data.merges.length; i++) {
      const pair = data.merges[i];
      if (pair && pair.length >= 2) {
        ranks.set(`${pair[0]} ${pair[1]}`, i);
      }
    }
    bpeRankCache.set(data, ranks);
  }
  return ranks;
}

function bpeEncodeWord(word: string, ranks: Map<string, number>): string[] {
  if (!word) return [];
  const chars = Array.from(word);
  let pieces: string[] = chars.slice(0, -1);
  pieces.push(`${chars[chars.length - 1]}</w>`);

  while (pieces.length > 1) {
    let bestRank = Number.POSITIVE_INFINITY;
    let bestPairA = '';
    let bestPairB = '';
    for (let i = 0; i < pieces.length - 1; i++) {
      const rank = ranks.get(`${pieces[i]} ${pieces[i + 1]}`);
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank;
        bestPairA = pieces[i];
        bestPairB = pieces[i + 1];
      }
    }
    if (bestRank === Number.POSITIVE_INFINITY) break;

    const merged: string[] = [];
    let i = 0;
    while (i < pieces.length) {
      if (i < pieces.length - 1 && pieces[i] === bestPairA && pieces[i + 1] === bestPairB) {
        merged.push(bestPairA + bestPairB);
        i += 2;
      } else {
        merged.push(pieces[i]);
        i += 1;
      }
    }
    pieces = merged;
  }
  return pieces;
}

export function encodePromptToClipIds(
  prompt: string,
  tokenizerData?: ClipTokenizerData | null,
): BigInt64Array {
  const maxLen = tokenizerData?.maxLength ?? CLIP_MAX_LENGTH;
  const bosId = tokenizerData?.bosTokenId ?? CLIP_BOS_TOKEN;
  const eosId = tokenizerData?.eosTokenId ?? CLIP_EOS_TOKEN;
  const padId = tokenizerData?.padTokenId ?? eosId;

  const ids = new BigInt64Array(maxLen);
  ids.fill(BigInt(padId));
  ids[0] = BigInt(bosId);

  const normalized = prompt.trim().toLowerCase().replace(/\s+/g, ' ');
  if (!normalized) {
    ids[1] = BigInt(eosId);
    return ids;
  }

  // Standard CLIP pre-tokenization pattern (contractions, letters, digits, punctuation)
  const rawTokens =
    normalized.match(/'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\s a-z0-9]+/g) ||
    normalized.split(' ');

  let cursor = 1;

  if (tokenizerData && tokenizerData.vocab) {
    const vocab = tokenizerData.vocab;
    const ranks = getBpeRanks(tokenizerData);

    for (const rawWord of rawTokens) {
      if (cursor >= maxLen - 1) break;
      const bpePieces = ranks.size > 0 ? bpeEncodeWord(rawWord, ranks) : [`${rawWord}</w>`];
      for (const piece of bpePieces) {
        if (cursor >= maxLen - 1) break;
        if (piece in vocab) {
          ids[cursor++] = BigInt(vocab[piece]);
        } else if (rawWord in vocab) {
          ids[cursor++] = BigInt(vocab[rawWord]);
        }
      }
    }
  } else {
    // Deterministic hash token IDs in valid CLIP range [1, 49405]
    for (const word of rawTokens) {
      if (cursor >= maxLen - 1) break;
      let h = 2166136261 >>> 0;
      for (let i = 0; i < word.length; i++) {
        h ^= word.charCodeAt(i);
        h = Math.imul(h, 16777619) >>> 0;
      }
      ids[cursor++] = BigInt((h % 49400) + 1);
    }
  }

  if (cursor < maxLen) {
    ids[cursor] = BigInt(eosId);
  }
  return ids;
}
