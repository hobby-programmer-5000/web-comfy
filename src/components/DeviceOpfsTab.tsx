import React, { useEffect, useState } from 'react';
import {
  CloudDownload,
  Cpu,
  HardDrive,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import type { HardwareProfile, OpfsFileEntry } from '../types/webcomfy';
import {
  clearOpfsStore,
  deleteOpfsFile,
  downloadUrlToOpfs,
  importLocalFileToOpfs,
  listOpfsFiles,
} from '../engine/opfsStore';
import { matchOpfsStageFiles } from '../engine/dagScheduler';
import {
  DEFAULT_HF_SDXS_BASE_URL,
  DEFAULT_HF_SDXS_REPO,
  DEFAULT_HF_SDXS_REPO_URL,
  downloadSdxsBundleToOpfs,
} from '../engine/hfBundleLoader';

interface Props {
  profile: HardwareProfile | null;
  onRefreshProfile: () => void;
}

function fmtBytes(b: number | null | undefined): string {
  if (!b || b <= 0) return '0 B';
  if (b >= 1024 ** 3) return `${(b / 1024 ** 3).toFixed(2)} GB`;
  if (b >= 1024 ** 2) return `${(b / 1024 ** 2).toFixed(2)} MB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${b} B`;
}

export const DeviceOpfsTab: React.FC<Props> = ({ profile, onRefreshProfile }) => {
  const [files, setFiles] = useState<OpfsFileEntry[]>([]);
  const [busyMsg, setBusyMsg] = useState<string | null>(null);
  const [hfBusy, setHfBusy] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [remoteUrl, setRemoteUrl] = useState('');
  const [remoteFileName, setRemoteFileName] = useState('taesd_decoder.onnx');

  const isLocalServer =
    typeof window !== 'undefined' &&
    /^(localhost|127\.0\.0\.1|192\.168\.|10\.|172\.)/.test(window.location.hostname);

  const fileNames = files.map((f) => f.name);
  const clipMatch = matchOpfsStageFiles(fileNames, 'clip');
  const unetMatch = matchOpfsStageFiles(fileNames, 'unet');
  const vaeMatch = matchOpfsStageFiles(fileNames, 'taesd').onnx
    ? matchOpfsStageFiles(fileNames, 'taesd')
    : matchOpfsStageFiles(fileNames, 'full_vae');
  const hasTokenizer = fileNames.includes('clip_tokenizer.json');
  const hasClipReady = Boolean(clipMatch.onnx && clipMatch.externals.length > 0);
  const hasUnetReady = Boolean(unetMatch.onnx && unetMatch.externals.length > 0);
  const hasVaeReady = Boolean(vaeMatch.onnx);

  const refreshFiles = async () => {
    const list = await listOpfsFiles();
    setFiles(list);
  };

  useEffect(() => {
    void refreshFiles();
  }, []);

  const importFileList = async (selected: File[]) => {
    if (selected.length === 0) return;
    // Allow users to Ctrl+A the entire webcomfy_export/ folder without storing PNG preview images
    const modelFiles = selected.filter((f) => /\.(onnx|data|json|bin)$/i.test(f.name));
    const skippedCount = selected.length - modelFiles.length;
    if (modelFiles.length === 0) {
      setBusyMsg('선택한 파일 중 모델 파일(.onnx / .onnx.data / .json)이 없습니다.');
      return;
    }
    try {
      for (let i = 0; i < modelFiles.length; i++) {
        const file = modelFiles[i];
        setBusyMsg(`[${i + 1}/${modelFiles.length}] OPFS 청크 스트리밍 저장 중: ${file.name}...`);
        await importLocalFileToOpfs(file, file.name, 16 * 1024 * 1024, (written, total) => {
          const pct = Math.round((written / Math.max(1, total)) * 100);
          setBusyMsg(`[${i + 1}/${modelFiles.length}] OPFS 저장 중: ${file.name} (${pct}%)`);
        });
      }
      const skipNote = skippedCount > 0 ? ` (비모델 ${skippedCount}개 제외)` : '';
      setBusyMsg(`완료! 총 ${modelFiles.length}개 파일이 OPFS에 영구 저장되었습니다${skipNote}. 이제 Tab 1(DAG 스튜디오)에서 실사 생성을 실행하세요.`);
      await refreshFiles();
    } catch (err) {
      setBusyMsg(`임포트 실패: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleLocalImport = async (ev: React.ChangeEvent<HTMLInputElement>) => {
    const selected = ev.target.files ? Array.from(ev.target.files) : [];
    try {
      await importFileList(selected);
    } finally {
      ev.target.value = '';
    }
  };

  const handleDropFiles = async (ev: React.DragEvent<HTMLLabelElement>) => {
    ev.preventDefault();
    setDragActive(false);
    const dropped = Array.from(ev.dataTransfer.files || []);
    await importFileList(dropped);
  };

  const handleRemoteUrlChange = (nextUrl: string) => {
    setRemoteUrl(nextUrl);
    try {
      const cleaned = nextUrl.trim().split('?')[0];
      const base = cleaned.split('/').pop();
      if (base && /\.(onnx|data|json|bin)$/i.test(base)) {
        setRemoteFileName(base);
      }
    } catch {
      // Ignore invalid partial URL
    }
  };

  const handleRemoteDownload = async () => {
    if (!remoteUrl.trim()) {
      setBusyMsg('다운로드할 HTTPS/Hugging Face URL을 먼저 입력해 주세요. PC/폰에 있는 6개 파일을 올리려면 왼쪽 점선 박스를 클릭하거나 파일을 드래그하세요.');
      return;
    }
    if (!remoteFileName.trim()) {
      setBusyMsg('OPFS에 저장할 파일명을 입력해 주세요 (예: unet_denoiser.onnx).');
      return;
    }
    try {
      setBusyMsg(`CORS 스트리밍 다운로드 → OPFS: ${remoteFileName}...`);
      await downloadUrlToOpfs(remoteUrl.trim(), remoteFileName.trim(), (loaded, total) => {
        const pct = total ? ` (${Math.round((loaded / total) * 100)}%)` : '';
        setBusyMsg(`OPFS 스트리밍 중: ${fmtBytes(loaded)}${pct}`);
      });
      setBusyMsg(`다운로드 완료: ${remoteFileName}`);
      await refreshFiles();
    } catch (err) {
      setBusyMsg(`다운로드 실패: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDelete = async (name: string) => {
    await deleteOpfsFile(name);
    await refreshFiles();
  };

  const handleClearAll = async () => {
    const removed = await clearOpfsStore();
    setBusyMsg(`OPFS 모델 캐시 ${removed}개 삭제 완료`);
    await refreshFiles();
  };

  const handleDownloadHfBundle = async () => {
    setHfBusy(true);
    try {
      const res = await downloadSdxsBundleToOpfs(DEFAULT_HF_SDXS_BASE_URL, (p) => {
        setBusyMsg(p.statusText);
      });
      setBusyMsg(
        `완료! Hugging Face (${DEFAULT_HF_SDXS_REPO})에서 ${res.downloaded}개 다운로드 · ${res.skipped}개 캐시 재사용 완료. 이제 Tab 1(DAG 스튜디오)에서 512×512 실사를 생성하세요.`,
      );
      await refreshFiles();
    } catch (err) {
      setBusyMsg(`Hugging Face 번들 다운로드 실패: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setHfBusy(false);
    }
  };

  const handleLoadLocalBundle = async () => {
    try {
      setBusyMsg('로컬 변환 매니페스트 확인 중 (/local-models/webcomfy-manifest.json)...');
      const res = await fetch('./local-models/webcomfy-manifest.json', { cache: 'no-store' });
      if (!res.ok) {
        throw new Error(`로컬 번들을 찾을 수 없습니다 (HTTP ${res.status}). 먼저 export_webcomfy_models.py를 실행하세요.`);
      }
      const manifest = (await res.json()) as {
        modelName?: string;
        stages: {
          clip?: { onnx?: string; externalData?: string[]; tokenizerFile?: string };
          unet?: { onnx?: string; externalData?: string[] };
          taesd?: { onnx?: string; externalData?: string[] };
          fullVae?: { onnx?: string; externalData?: string[] };
        };
      };

      const queue: string[] = [];
      const addStage = (st?: { onnx?: string; externalData?: string[]; tokenizerFile?: string }) => {
        if (!st) return;
        if (st.tokenizerFile) queue.push(st.tokenizerFile);
        if (st.onnx) queue.push(st.onnx);
        for (const ext of st.externalData || []) queue.push(ext);
      };
      addStage(manifest.stages.clip);
      addStage(manifest.stages.unet);
      addStage(manifest.stages.taesd);
      addStage(manifest.stages.fullVae);

      for (let i = 0; i < queue.length; i++) {
        const fileName = queue[i];
        setBusyMsg(`[${i + 1}/${queue.length}] OPFS 스트리밍 로드 중: ${fileName}...`);
        await downloadUrlToOpfs(`./local-models/${fileName}`, fileName, (loaded, total) => {
          const pct = total ? ` (${Math.round((loaded / total) * 100)}%)` : '';
          setBusyMsg(`[${i + 1}/${queue.length}] ${fileName}: ${fmtBytes(loaded)}${pct}`);
        });
      }
      setBusyMsg(`완료! ${manifest.modelName || 'SDXS'} (${queue.length}개 파일)이 OPFS에 로드되었습니다. 이제 Tab 1(DAG 스튜디오)에서 실사 생성을 실행하세요.`);
      await refreshFiles();
    } catch (err) {
      setBusyMsg(`로컬 번들 로드 실패: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="space-y-4">
      {/* Hardware & Mobile Limits Diagnostics */}
      <div className="glass-panel rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Cpu className="w-4 h-4 text-cyan-400" />
            WebGPU 하드웨어 프로파일 &amp; 모바일 메모리 한계 진단
          </h2>
          <button
            type="button"
            onClick={onRefreshProfile}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-300 hover:text-cyan-300 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" /> 다시 측정
          </button>
        </div>

        {profile ? (
          <div className="space-y-3">
            <div
              className={`rounded-xl border p-3 text-xs flex items-start gap-2.5 ${
                profile.mobileBudget.riskTier === 'tight-mobile'
                  ? 'bg-amber-950/40 border-amber-500/40 text-amber-200'
                  : 'bg-emerald-950/35 border-emerald-500/35 text-emerald-200'
              }`}
            >
              {profile.mobileBudget.riskTier === 'tight-mobile' ? (
                <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
              ) : (
                <ShieldCheck className="w-4 h-4 shrink-0 mt-0.5 text-emerald-400" />
              )}
              <div>
                <div className="font-semibold mb-0.5">{profile.platformLabel}</div>
                <div>{profile.mobileBudget.summary}</div>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs mono-num">
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">GPU Adapter</div>
                <div className="text-slate-100 font-semibold truncate" title={profile.adapterInfo.description}>
                  {profile.adapterInfo.description}
                </div>
                <div className="text-[10px] text-slate-500">
                  {profile.adapterInfo.vendor} / {profile.adapterInfo.architecture}
                </div>
              </div>
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">maxBufferSize / Binding</div>
                <div className="text-cyan-300 font-semibold">
                  {fmtBytes(profile.limits.maxBufferSize)}
                </div>
                <div className="text-[10px] text-slate-400">
                  Binding: {fmtBytes(profile.limits.maxStorageBufferBindingSize)}
                </div>
              </div>
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">WebGPU 확장 기능</div>
                <div className="flex flex-wrap gap-1 mt-0.5">
                  <span className={`px-1.5 py-0.5 rounded text-[10px] ${profile.features.shaderF16 ? 'bg-emerald-500/20 text-emerald-300' : 'bg-slate-800 text-slate-500'}`}>
                    f16:{profile.features.shaderF16 ? 'ON' : 'NO'}
                  </span>
                  <span className={`px-1.5 py-0.5 rounded text-[10px] ${profile.features.subgroups ? 'bg-emerald-500/20 text-emerald-300' : 'bg-slate-800 text-slate-500'}`}>
                    subgroups:{profile.features.subgroups ? 'ON' : 'NO'}
                  </span>
                  <span className={`px-1.5 py-0.5 rounded text-[10px] ${profile.features.timestampQuery ? 'bg-cyan-500/20 text-cyan-300' : 'bg-slate-800 text-slate-500'}`}>
                    ts:{profile.features.timestampQuery ? 'ON' : 'NO'}
                  </span>
                </div>
              </div>
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">OPFS SyncAccessHandle</div>
                <div className="text-emerald-300 font-semibold">
                  {profile.opfs.syncAccessHandleSupported ? 'ACTIVE (Worker)' : 'Async Fallback'}
                </div>
                <div className="text-[10px] text-slate-400">
                  W: {profile.opfs.writeMBps ?? '-'} MB/s · R: {profile.opfs.readMBps ?? '-'} MB/s
                </div>
              </div>
            </div>

            <div className="flex flex-wrap gap-3 text-[11px] mono-num text-slate-400 pt-1">
              <span>crossOriginIsolated: <strong className={profile.crossOriginIsolated ? 'text-emerald-300' : 'text-amber-300'}>{String(profile.crossOriginIsolated)}</strong></span>
              <span>safeChunkMB: <strong className="text-cyan-300">{profile.mobileBudget.safeChunkMB} MB</strong></span>
              <span>recommendedStagePeak: <strong className="text-cyan-300">{profile.mobileBudget.recommendedStagePeakMB} MB</strong></span>
              <span>Storage: {fmtBytes(profile.opfs.usageBytes)} / {fmtBytes(profile.opfs.quotaBytes)}</span>
            </div>
          </div>
        ) : (
          <div className="text-xs text-slate-400">하드웨어 프로파일 측정 중...</div>
        )}
      </div>

      {/* OPFS Sharded Model Store */}
      <div className="glass-panel rounded-2xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <HardDrive className="w-4 h-4 text-emerald-400" />
              OPFS 온디바이스 모델 샤드 저장소 (`webcomfy-models/`)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 leading-relaxed">
              이 사이트(GitHub Pages)는 692 MB 서드파티 모델 가중치를 직접 저장하지 않습니다. 실사 생성을 위해{' '}
              <strong className="text-slate-200">
                Hugging Face Hub (
                <a
                  href={DEFAULT_HF_SDXS_REPO_URL}
                  target="_blank"
                  rel="noreferrer"
                  className="text-cyan-300 underline hover:text-cyan-200"
                >
                  {DEFAULT_HF_SDXS_REPO}
                </a>
                , CreativeML Open RAIL++-M)
              </strong>
              에서 1회 원클릭 다운로드하여 브라우저 OPFS에 영구 캐시하거나, Colab/로컬에서 직접 변환한 파일을 아래에서 업로드(선택/드래그)해 사용할 수 있습니다.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={hfBusy}
              onClick={handleDownloadHfBundle}
              className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-cyan-300 disabled:opacity-50 cursor-pointer"
            >
              <CloudDownload className="w-3.5 h-3.5" />
              {hfBusy ? 'Hugging Face 다운로드 중...' : 'Hugging Face에서 SDXS 실사 모델 받기 (692 MB)'}
            </button>
            {isLocalServer && (
              <button
                type="button"
                disabled={hfBusy}
                onClick={handleLoadLocalBundle}
                className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50 cursor-pointer"
              >
                <CloudDownload className="w-3.5 h-3.5" /> 로컬 서버(/local-models/) 원클릭 로드
              </button>
            )}
            {files.length > 0 && (
              <button
                type="button"
                disabled={hfBusy}
                onClick={handleClearAll}
                className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 text-xs text-rose-300 hover:bg-rose-500/20 disabled:opacity-50 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" /> 전체 비우기
              </button>
            )}
          </div>
        </div>

        {/* 6-File Real Model Completeness Pills */}
        <div className="flex flex-wrap items-center gap-1.5 text-[11px] mono-num">
          <span className={`px-2 py-0.5 rounded-md border ${hasTokenizer ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300' : 'bg-slate-900 border-slate-700 text-slate-400'}`}>
            Tokenizer: {hasTokenizer ? 'READY' : '미적재'}
          </span>
          <span className={`px-2 py-0.5 rounded-md border ${hasClipReady ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300' : 'bg-slate-900 border-slate-700 text-slate-400'}`}>
            CLIP (.onnx+.data): {hasClipReady ? 'READY' : '미적재'}
          </span>
          <span className={`px-2 py-0.5 rounded-md border ${hasUnetReady ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300' : 'bg-slate-900 border-slate-700 text-slate-400'}`}>
            UNet (.onnx+.data): {hasUnetReady ? 'READY' : '미적재'}
          </span>
          <span className={`px-2 py-0.5 rounded-md border ${hasVaeReady ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300' : 'bg-slate-900 border-slate-700 text-slate-400'}`}>
            VAE (taesd): {hasVaeReady ? 'READY' : '미적재'}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {/* Local Drag/Pick Import */}
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDropFiles}
            className={`rounded-xl border-2 border-dashed p-3.5 flex flex-col items-center justify-center text-center cursor-pointer transition ${
              dragActive
                ? 'border-cyan-300 bg-cyan-950/40'
                : 'border-cyan-500/50 bg-slate-950/70 hover:border-cyan-400 hover:bg-slate-900/70'
            }`}
          >
            <Upload className="w-5 h-5 text-cyan-400 mb-1.5" />
            <span className="text-xs font-semibold text-cyan-200">
              여기를 클릭하거나 6개 모델 파일을 드래그해서 넣기 (16MB 청크 스트리밍)
            </span>
            <span className="text-[11px] text-slate-400 mt-1">
              <code>clip_tokenizer.json</code> · <code>clip_*</code> · <code>unet_*</code> · <code>taesd_decoder.onnx</code> (Ctrl+A 전체 선택 가능)
            </span>
            <input type="file" multiple className="hidden" onChange={handleLocalImport} />
          </label>

          {/* Remote HF URL Stream */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-2 text-xs">
            <div className="font-medium text-slate-200 flex items-center gap-1.5">
              <CloudDownload className="w-4 h-4 text-emerald-400" />
              Hugging Face / HTTPS URL → OPFS 직접 스트리밍 (URL 입력 필수)
            </div>
            <input
              type="url"
              placeholder="직접 다운로드할 https://... URL을 붙여넣으세요"
              value={remoteUrl}
              onChange={(e) => handleRemoteUrlChange(e.target.value)}
              className="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 text-slate-100"
            />
            <div className="flex gap-2">
              <input
                type="text"
                placeholder="OPFS 저장 파일명 (예: unet_denoiser.onnx)"
                value={remoteFileName}
                onChange={(e) => setRemoteFileName(e.target.value)}
                className="flex-1 rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 mono-num text-slate-100"
              />
              <button
                type="button"
                onClick={handleRemoteDownload}
                className={`rounded-lg px-3 py-1.5 font-semibold cursor-pointer ${
                  remoteUrl.trim()
                    ? 'bg-emerald-500 text-slate-950 hover:bg-emerald-400'
                    : 'bg-slate-800 text-slate-400 hover:bg-slate-700'
                }`}
              >
                스트리밍 저장
              </button>
            </div>
          </div>
        </div>

        {busyMsg && (
          <div className="rounded-lg bg-slate-950 border border-cyan-500/30 px-3 py-2 text-xs text-cyan-200 mono-num">
            {busyMsg}
          </div>
        )}

        {/* Stored File Table */}
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 overflow-hidden">
          {files.length === 0 ? (
            <div className="p-4 text-center text-xs text-slate-500">
              현재 OPFS에 저장된 모델 샤드가 없습니다. Policy 벤치마크를 실행하거나 ONNX 모델을 임포트하면 여기에 표시됩니다.
            </div>
          ) : (
            <table className="w-full text-left text-xs mono-num">
              <thead className="bg-slate-900/90 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 px-3">File Name</th>
                  <th className="py-2 px-3">Size</th>
                  <th className="py-2 px-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {files.map((f) => (
                  <tr key={f.name} className="border-b border-slate-800/60 text-slate-200">
                    <td className="py-2 px-3 break-all">{f.name}</td>
                    <td className="py-2 px-3 text-cyan-300">{fmtBytes(f.sizeBytes)}</td>
                    <td className="py-2 px-3 text-right">
                      <button
                        type="button"
                        onClick={() => handleDelete(f.name)}
                        className="text-slate-400 hover:text-rose-400 cursor-pointer"
                        title="삭제"
                      >
                        <Trash2 className="w-3.5 h-3.5 inline" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
};
