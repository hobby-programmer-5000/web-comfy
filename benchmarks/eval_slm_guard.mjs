/**
 * WebComfy Mobile — Real Multi-SLM RLAIF Guardrail Quantitative Benchmark
 * Evaluates actual quantized ONNX SLMs via @huggingface/transformers on 12 diverse visual prompts:
 *   - onnx-community/SmolLM2-135M-Instruct-ONNX (vocab 49,152, d=576 -> 54.0 MiB FP16 embed)
 *   - onnx-community/SmolLM2-360M-Instruct-ONNX (vocab 49,152, d=960 -> 90.0 MiB FP16 embed)
 *   - onnx-community/gemma-3-270m-it-ONNX       (vocab 262,144, d=640 -> 320.0 MiB FP16 embed)
 * Measures raw degeneration (backticks/loops/drift) vs post-slmGuard acceptance & subject preservation.
 */

import fs from 'node:fs';
import path from 'node:path';
import { pipeline, env } from '@huggingface/transformers';

env.allowLocalModels = false;

const MODELS = [
  { id: 'onnx-community/SmolLM2-135M-Instruct-ONNX', dtype: 'q4', vocab: 49152, hidden: 576 },
  { id: 'onnx-community/SmolLM2-360M-Instruct-ONNX', dtype: 'q4', vocab: 49152, hidden: 960 },
  { id: 'onnx-community/gemma-3-270m-it-ONNX', dtype: 'q4', vocab: 262144, hidden: 640 },
];

const PROMPTS = [
  'cyberpunk seoul alleyway in rain, neon reflections on wet asphalt, cinematic lighting',
  'alpine snow mountain reflected in crystal turquoise lake at golden sunrise, 35mm landscape photography, crisp clouds',
  'minimalist celadon ceramic vase with cherry blossom branch on warm oak table, soft window studio lighting, macro photo',
  'fluffy orange tabby cat wearing detailed white astronaut helmet, glowing nebula reflection on glass visor, cinematic portrait',
  'cozy rainy bookstore in tokyo at night, warm lamp light',
  'aerial view of sunlit turquoise ocean waves crashing on black volcanic sand beach',
  'portrait of a vintage brass watchmaker working under warm desk lamp',
  'traditional korean hanok courtyard covered in fresh winter snow at dawn',
  'handcrafted steaming ramen bowl on wooden counter, soft warm food photography',
  'bioluminescent jellyfish glowing in deep dark ocean water, macro nature photo',
  'retro 1980s neon arcade hall with glowing crt cabinets and reflections',
  'misty scottish highlands stone castle on green cliff at golden hour',
];

// Exact mirror of src/engine/slmGuard.ts
function sanitizeSlmExpandedPrompt(originalPrompt, rawModelOutput, isChatTemplate) {
  const safeOriginal = originalPrompt.trim();
  const cleaned = rawModelOutput
    .replace(/<think>[\s\S]*?<\/think>/gi, ' ')
    .replace(/```[\s\S]*?```/g, (block) => block.replace(/```[a-zA-Z]*\s*/g, ' ').replace(/```/g, ' '))
    .replace(/`+/g, ' ')
    .replace(/^(expanded\s*prompt|prompt|output|result)\s*[:\-]\s*/i, '')
    .replace(/^["'\s]+|["'\s]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();

  const words = cleaned.toLowerCase().match(/[a-z]{3,}/g) || [];
  const uniqueWords = new Set(words);
  if (words.length < 4 || uniqueWords.size < 4) {
    return { prompt: safeOriginal, accepted: false, category: 'degenerate_empty' };
  }
  const diversityRatio = uniqueWords.size / words.length;
  if (diversityRatio < 0.55) {
    return { prompt: safeOriginal, accepted: false, category: 'repetition_loop' };
  }

  const origKeywords = (safeOriginal.toLowerCase().match(/[a-z]{4,}/g) || []).filter(
    (w) => !['with', 'that', 'this', 'from', 'into', 'over', 'very', 'high', 'photo'].includes(w),
  );
  if (origKeywords.length >= 2) {
    const overlap = origKeywords.some((kw) => uniqueWords.has(kw) || cleaned.toLowerCase().includes(kw));
    if (!overlap) {
      return { prompt: `${safeOriginal}, ${cleaned}`.slice(0, 260), accepted: true, category: 'merged_drift' };
    }
  }
  return {
    prompt: (isChatTemplate ? cleaned : `${safeOriginal}, ${cleaned}`).slice(0, 260),
    accepted: true,
    category: 'clean_rewrite',
  };
}

function hasRawArtifact(raw) {
  return /```|\[expand\]|<think>|^(prompt|output|expanded prompt)\s*:/i.test(raw.trim());
}

async function main() {
  const results = [];

  for (const m of MODELS) {
    console.log(`\n=== Evaluating ${m.id} (${m.dtype}) ===`);
    const tLoad = performance.now();
    const gen = await pipeline('text-generation', m.id, { dtype: m.dtype });
    const loadMs = Number((performance.now() - tLoad).toFixed(1));
    const hasChatTemplate = Boolean(gen.tokenizer?.chat_template);

    const perPrompt = [];
    let rawArtifactCount = 0;
    let guardBlockedCount = 0;
    let guardMergedCount = 0;
    let cleanRewriteCount = 0;
    let subjectPreservedCount = 0;

    for (const p of PROMPTS) {
      const instruction = `Rewrite the following idea into one concise comma-separated image generation prompt (subject, lighting, camera lens, atmosphere, max 35 words). Output ONLY the prompt, no explanations:\n${p}`;
      const input = hasChatTemplate ? [{ role: 'user', content: instruction }] : `Visual image prompt for "${p}": detailed photography,`;

      const t0 = performance.now();
      const out = await gen(input, {
        max_new_tokens: 56,
        do_sample: false,
        repetition_penalty: 1.2,
        no_repeat_ngram_size: 3,
        return_full_text: false,
      });
      const elapsedMs = Number((performance.now() - t0).toFixed(1));

      let raw = '';
      if (Array.isArray(out) && out.length > 0) {
        const first = out[0];
        if (typeof first.generated_text === 'string') raw = first.generated_text;
        else if (Array.isArray(first.generated_text)) {
          raw = String(first.generated_text[first.generated_text.length - 1]?.content || '');
        }
      }

      const rawArtifact = hasRawArtifact(raw);
      if (rawArtifact) rawArtifactCount += 1;

      const checked = sanitizeSlmExpandedPrompt(p, raw, hasChatTemplate);
      if (!checked.accepted) guardBlockedCount += 1;
      else if (checked.category === 'merged_drift') guardMergedCount += 1;
      else cleanRewriteCount += 1;

      const origKeys = (p.toLowerCase().match(/[a-z]{4,}/g) || []).filter(
        (w) => !['with', 'that', 'this', 'from', 'into', 'over', 'very', 'high', 'photo'].includes(w),
      );
      const preserved = origKeys.some((k) => checked.prompt.toLowerCase().includes(k));
      if (preserved) subjectPreservedCount += 1;

      perPrompt.push({
        original: p,
        raw: raw.slice(0, 180),
        final: checked.prompt,
        category: checked.category,
        rawArtifact,
        preserved,
        elapsedMs,
      });
    }

    if (typeof gen.dispose === 'function') await gen.dispose();

    const embedFp16MiB = Number(((m.vocab * m.hidden * 2) / (1024 * 1024)).toFixed(2));
    const avgMs = Number((perPrompt.reduce((a, b) => a + b.elapsedMs, 0) / perPrompt.length).toFixed(1));
    results.push({
      modelId: m.id,
      dtype: m.dtype,
      vocabSize: m.vocab,
      hiddenSize: m.hidden,
      embedFp16MiB,
      exceeds128MBBinding: embedFp16MiB > 128,
      loadMs,
      avgInferenceMsCpu: avgMs,
      promptCount: PROMPTS.length,
      rawArtifactCount,
      cleanRewriteCount,
      guardMergedCount,
      guardBlockedCount,
      subjectPreservationRate: Number((subjectPreservedCount / PROMPTS.length).toFixed(4)),
      samples: perPrompt.slice(0, 4),
    });
  }

  const outPath = path.resolve(process.cwd(), 'benchmarks', 'paper_slm_guard_eval.json');
  fs.writeFileSync(outPath, JSON.stringify({ evaluatedAt: new Date().toISOString(), results }, null, 2));
  console.log('\nSaved:', outPath);
  console.log(JSON.stringify(results.map(({ samples, ...rest }) => rest), null, 2));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
