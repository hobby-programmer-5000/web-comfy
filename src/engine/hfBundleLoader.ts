import { downloadUrlToOpfs, listOpfsFiles } from './opfsStore';

export const DEFAULT_HF_SDXS_REPO = 'shin91/sdxs-512-0.9-webcomfy-q4f16';
export const DEFAULT_HF_SDXS_BASE_URL = `https://huggingface.co/${DEFAULT_HF_SDXS_REPO}/resolve/main`;
export const DEFAULT_HF_SDXS_REPO_URL = `https://huggingface.co/${DEFAULT_HF_SDXS_REPO}`;

export interface BundleFileSpec {
  fileName: string;
  expectedMinBytes: number;
}

export const DEFAULT_SDXS_BUNDLE_FILES: BundleFileSpec[] = [
  { fileName: 'clip_tokenizer.json', expectedMinBytes: 500_000 },
  { fileName: 'clip_text_encoder.onnx', expectedMinBytes: 200_000 },
  { fileName: 'clip_text_encoder.onnx.data', expectedMinBytes: 200_000_000 },
  { fileName: 'unet_denoiser.onnx', expectedMinBytes: 400_000 },
  { fileName: 'unet_denoiser.onnx.data', expectedMinBytes: 350_000_000 },
  { fileName: 'taesd_decoder.onnx', expectedMinBytes: 3_000_000 },
];

export interface BundleDownloadProgress {
  fileIndex: number;
  totalFiles: number;
  fileName: string;
  loadedBytes: number;
  totalBytes: number | null;
  skipped?: boolean;
  statusText: string;
}

function fmtMB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * Streams the decoupled 6-file SDXS-512-0.9 q4f16 ONNX bundle from a CORS-enabled
 * Hugging Face Hub repo (or local `/local-models/` mount) straight into browser OPFS.
 * Automatically skips files already cached in OPFS with valid size so interrupted downloads resume cleanly.
 */
export async function downloadSdxsBundleToOpfs(
  baseUrl: string = DEFAULT_HF_SDXS_BASE_URL,
  onProgress?: (p: BundleDownloadProgress) => void,
  options?: { forceRedownload?: boolean },
): Promise<{ downloaded: number; skipped: number; totalFiles: number; modelName: string }> {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  let modelName = 'sdxs-512-0.9-webcomfy-q4f16';
  let queue: BundleFileSpec[] = [...DEFAULT_SDXS_BUNDLE_FILES];

  try {
    const manifestRes = await fetch(`${cleanBase}/webcomfy-manifest.json`, {
      mode: 'cors',
      cache: 'no-store',
    });
    if (manifestRes.ok) {
      const manifest = (await manifestRes.json()) as {
        modelName?: string;
        stages?: {
          clip?: { onnx?: string; externalData?: string[]; tokenizerFile?: string };
          unet?: { onnx?: string; externalData?: string[] };
          taesd?: { onnx?: string; externalData?: string[] };
          fullVae?: { onnx?: string; externalData?: string[] };
        };
      };
      if (manifest.modelName) modelName = manifest.modelName;
      if (manifest.stages) {
        const names: string[] = [];
        const addStage = (st?: { onnx?: string; externalData?: string[]; tokenizerFile?: string }) => {
          if (!st) return;
          if (st.tokenizerFile) names.push(st.tokenizerFile);
          if (st.onnx) names.push(st.onnx);
          for (const ext of st.externalData || []) names.push(ext);
        };
        addStage(manifest.stages.clip);
        addStage(manifest.stages.unet);
        addStage(manifest.stages.taesd);
        addStage(manifest.stages.fullVae);
        if (names.length >= 6) {
          queue = names.map((fileName) => {
            const known = DEFAULT_SDXS_BUNDLE_FILES.find((f) => f.fileName === fileName);
            return { fileName, expectedMinBytes: known?.expectedMinBytes ?? 1024 };
          });
        }
      }
    }
  } catch {
    // Fall back to canonical 6-file list if manifest fetch is unavailable
  }

  const existing = await listOpfsFiles();
  const existingMap = new Map(existing.map((f) => [f.name, f.sizeBytes]));

  let downloaded = 0;
  let skipped = 0;

  for (let i = 0; i < queue.length; i++) {
    const item = queue[i];
    const cachedSize = existingMap.get(item.fileName) ?? 0;
    if (!options?.forceRedownload && cachedSize >= item.expectedMinBytes) {
      skipped += 1;
      onProgress?.({
        fileIndex: i + 1,
        totalFiles: queue.length,
        fileName: item.fileName,
        loadedBytes: cachedSize,
        totalBytes: cachedSize,
        skipped: true,
        statusText: `[${i + 1}/${queue.length}] 이미 OPFS에 캐시됨: ${item.fileName} (${fmtMB(cachedSize)})`,
      });
      continue;
    }

    onProgress?.({
      fileIndex: i + 1,
      totalFiles: queue.length,
      fileName: item.fileName,
      loadedBytes: 0,
      totalBytes: null,
      statusText: `[${i + 1}/${queue.length}] Hugging Face에서 OPFS 스트리밍 시작: ${item.fileName}...`,
    });

    await downloadUrlToOpfs(`${cleanBase}/${item.fileName}`, item.fileName, (loaded, total) => {
      const pct = total ? ` (${Math.round((loaded / total) * 100)}%)` : '';
      onProgress?.({
        fileIndex: i + 1,
        totalFiles: queue.length,
        fileName: item.fileName,
        loadedBytes: loaded,
        totalBytes: total,
        statusText: `[${i + 1}/${queue.length}] ${item.fileName}: ${fmtMB(loaded)}${total ? ` / ${fmtMB(total)}` : ''}${pct}`,
      });
    });
    downloaded += 1;
  }

  return { downloaded, skipped, totalFiles: queue.length, modelName };
}
