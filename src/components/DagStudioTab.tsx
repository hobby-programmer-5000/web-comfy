import React, { useEffect, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  CloudDownload,
  Cpu,
  Dices,
  Download,
  Layers,
  Play,
  RefreshCw,
  Sparkles,
  Trash2,
} from 'lucide-react';
import type {
  DagNodeStatus,
  DagRunConfig,
  DagRunSummary,
  HardwareProfile,
  MemoryPolicy,
  VaeDecodeMode,
  VramTelemetrySample,
} from '../types/webcomfy';
import { clearDagArtifactCache, executeWebComfyDag, matchOpfsStageFiles } from '../engine/dagScheduler';
import {
  DEFAULT_HF_SDXS_BASE_URL,
  DEFAULT_HF_SDXS_REPO,
  DEFAULT_HF_SDXS_REPO_URL,
  downloadSdxsBundleToOpfs,
} from '../engine/hfBundleLoader';
import { listOpfsFiles } from '../engine/opfsStore';
import { VramTimelineChart } from './VramTimelineChart';

const VERIFIED_SLM_MODELS = [
  {
    id: 'onnx-community/SmolLM2-360M-Instruct-ONNX',
    label: 'SmolLM2 360M Instruct (q4f16 · 모바일 128MB 바인딩 안전 추천)',
    highVocabBindingRisk: false,
  },
  {
    id: 'onnx-community/SmolLM2-135M-Instruct-ONNX',
    label: 'SmolLM2 135M Instruct (q4f16 · 112MB 초경량 모바일)',
    highVocabBindingRisk: false,
  },
  {
    id: 'onnx-community/gemma-3-270m-it-ONNX',
    label: 'Gemma 3 270M IT (q4f16 · 데스크톱 추천 / 262K 어휘)',
    highVocabBindingRisk: true,
  },
  {
    id: 'onnx-community/Qwen3-0.6B-ONNX',
    label: 'Qwen3 0.6B (q4f16 · /no_think 데스크톱 고품질)',
    highVocabBindingRisk: true,
  },
];

const PROMPT_PRESETS = [
  {
    label: '네온 서울 골목',
    seed: 42,
    prompt: 'cyberpunk seoul alleyway in rain, neon reflections on wet asphalt, cinematic lighting',
  },
  {
    label: '설산 호수 일출',
    seed: 1024,
    prompt: 'alpine snow mountain reflected in crystal turquoise lake at golden sunrise, 35mm landscape photography, crisp clouds',
  },
  {
    label: '스튜디오 도자기',
    seed: 777,
    prompt: 'minimalist celadon ceramic vase with cherry blossom branch on warm oak table, soft window studio lighting, macro photo',
  },
  {
    label: '고양이 우주비행사',
    seed: 2026,
    prompt: 'fluffy orange tabby cat wearing detailed white astronaut helmet, glowing nebula reflection on glass visor, cinematic portrait',
  },
];

interface DagStudioTabProps {
  profile?: HardwareProfile | null;
}

export const DagStudioTab: React.FC<DagStudioTabProps> = ({ profile }) => {
  const [config, setConfig] = useState<DagRunConfig>({
    prompt: 'cyberpunk seoul alleyway in rain, neon reflections on wet asphalt, cinematic lighting',
    negativePrompt: 'blurry, low quality, artifacts',
    enableSlmDirector: false,
    slmModelId: VERIFIED_SLM_MODELS[0].id,
    diffusionBackbone: 'sdxs-512-0.9',
    steps: 1,
    seed: 42,
    resolution: 512,
    vaeMode: 'tiled-vae',
    tileSize: 32,
    tileOverlap: 8,
    policy: 'C',
    cooldownMs: 40,
    remoteManifestBaseUrl: '',
  });

  // Auto-apply iOS Jetsam cooldown and desktop/mobile SLM defaults once hardware profile finishes probing
  useEffect(() => {
    if (!profile) return;
    setConfig((c) => {
      const nextCooldown = profile.isIOS ? 250 : c.cooldownMs;
      const isTightBinding = profile.limits.maxStorageBufferBindingSize <= 128 * 1024 * 1024;
      const nextSlm =
        !isTightBinding && !profile.isMobile && c.slmModelId === VERIFIED_SLM_MODELS[0].id
          ? 'onnx-community/gemma-3-270m-it-ONNX'
          : c.slmModelId;
      if (nextCooldown === c.cooldownMs && nextSlm === c.slmModelId) return c;
      return { ...c, cooldownMs: nextCooldown, slmModelId: nextSlm };
    });
  }, [profile]);

  const isTightBindingGpu = Boolean(
    profile && profile.limits.maxStorageBufferBindingSize <= 128 * 1024 * 1024,
  );
  const selectedSlmMeta = VERIFIED_SLM_MODELS.find((m) => m.id === config.slmModelId);

  const [running, setRunning] = useState(false);
  const [downloadingHf, setDownloadingHf] = useState(false);
  const [hfDownloadText, setHfDownloadText] = useState<string | null>(null);
  const [hfDownloadPct, setHfDownloadPct] = useState<number>(0);
  const [seedText, setSeedText] = useState('42');
  const [opfsStatus, setOpfsStatus] = useState<{
    checked: boolean;
    hasClip: boolean;
    hasUnet: boolean;
    hasVae: boolean;
    hasTokenizer: boolean;
  }>({ checked: false, hasClip: false, hasUnet: false, hasVae: false, hasTokenizer: false });
  const [nodes, setNodes] = useState<DagNodeStatus[]>([]);
  const [timeline, setTimeline] = useState<VramTelemetrySample[]>([]);
  const [summary, setSummary] = useState<DagRunSummary | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshOpfsStatus = async () => {
    const files = await listOpfsFiles();
    const names = files.map((f) => f.name);
    const clip = matchOpfsStageFiles(names, 'clip');
    const unet = matchOpfsStageFiles(names, 'unet');
    const vae = matchOpfsStageFiles(names, 'taesd').onnx ? matchOpfsStageFiles(names, 'taesd') : matchOpfsStageFiles(names, 'full_vae');
    setOpfsStatus({
      checked: true,
      hasClip: Boolean(clip.onnx && clip.externals.length > 0),
      hasUnet: Boolean(unet.onnx && unet.externals.length > 0),
      hasVae: Boolean(vae.onnx),
      hasTokenizer: names.includes('clip_tokenizer.json'),
    });
  };

  useEffect(() => {
    void refreshOpfsStatus();
  }, []);

  const handleOneClickHfDownload = async () => {
    setDownloadingHf(true);
    setErrorMsg(null);
    setHfDownloadPct(0);
    setHfDownloadText('Hugging Face Hub 연결 중...');
    try {
      const res = await downloadSdxsBundleToOpfs(DEFAULT_HF_SDXS_BASE_URL, (p) => {
        setHfDownloadText(p.statusText);
        const fileFrac = p.totalBytes ? Math.min(1, p.loadedBytes / p.totalBytes) : 0;
        const overall = Math.round(((p.fileIndex - 1 + fileFrac) / Math.max(1, p.totalFiles)) * 100);
        setHfDownloadPct(overall);
      });
      clearDagArtifactCache();
      await refreshOpfsStatus();
      setHfDownloadPct(100);
      setHfDownloadText(
        `완료! ${res.modelName} (${res.downloaded}개 다운로드 · ${res.skipped}개 캐시 재사용) OPFS 적재 완료 — 이제 Queue Prompt로 512×512 실사를 생성하세요.`,
      );
    } catch (err) {
      setErrorMsg(`Hugging Face 모델 다운로드 실패: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setDownloadingHf(false);
    }
  };

  const applySeed = (nextSeed: number) => {
    const safeSeed = Math.max(0, Math.min(2147483647, Math.trunc(nextSeed)));
    setSeedText(String(safeSeed));
    setConfig((c) => ({ ...c, seed: safeSeed }));
  };

  const runDag = async (overrideCfg?: DagRunConfig) => {
    const activeCfg = overrideCfg || config;
    setRunning(true);
    setErrorMsg(null);
    try {
      const res = await executeWebComfyDag(activeCfg, (liveNodes, liveTimeline) => {
        setNodes(liveNodes);
        setTimeline(liveTimeline);
      });
      setSummary(res);
      setNodes(res.nodes);
      setTimeline(res.timeline);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const rerunWithNewSeed = () => {
    const nextSeed = Math.floor(Math.random() * 999999);
    const nextCfg = { ...config, seed: nextSeed };
    setSeedText(String(nextSeed));
    setConfig(nextCfg);
    void runDag(nextCfg);
  };

  const rerunVaeToggle = () => {
    const nextVae: VaeDecodeMode = config.vaeMode === 'taesd' ? 'tiled-vae' : 'taesd';
    const nextCfg = { ...config, vaeMode: nextVae };
    setConfig(nextCfg);
    void runDag(nextCfg);
  };

  const stateBadge = (st: DagNodeStatus['state']) => {
    switch (st) {
      case 'running':
        return 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40 animate-pulse';
      case 'cached':
        return 'bg-violet-500/20 text-violet-300 border-violet-500/40';
      case 'done':
        return 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40';
      case 'error':
        return 'bg-rose-500/20 text-rose-300 border-rose-500/40';
      default:
        return 'bg-slate-800/80 text-slate-400 border-slate-700';
    }
  };

  return (
    <div className="space-y-4">
      {/* ComfyUI 4-Node Visual Flow */}
      <div className="glass-panel lab-grid-bg rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-cyan-400" />
              WebComfy 4-Node DAG Pipeline (모바일 순차 메모리 격리)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              각 노드는 독립 스테이지로 실행되며, 변경되지 않은 상위 노드는 ComfyUI 해시 캐시(`CACHED`)로 건너뜁니다.
            </p>
          </div>
          <div className="flex items-center gap-1.5 text-[11px] mono-num">
            <span className="rounded-lg bg-emerald-500/15 border border-emerald-500/30 px-2.5 py-1 text-emerald-300">
              Policy {config.policy}
            </span>
            <span className="rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1 text-slate-300">
              {config.diffusionBackbone} · {config.vaeMode.toUpperCase()}
            </span>
          </div>
        </div>

        {/* OPFS Real Model Readiness Banner */}
        {opfsStatus.checked && (
          <div
            className={`mb-3 rounded-xl border px-3 py-2.5 text-xs space-y-2 ${
              opfsStatus.hasClip && opfsStatus.hasUnet && opfsStatus.hasVae
                ? 'bg-emerald-950/35 border-emerald-500/40 text-emerald-200'
                : 'bg-amber-950/35 border-amber-500/40 text-amber-200'
            }`}
          >
            {opfsStatus.hasClip && opfsStatus.hasUnet && opfsStatus.hasVae ? (
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span>
                  <strong>실사 모델 OPFS 준비 완료:</strong> CLIP · UNet · VAE{opfsStatus.hasTokenizer ? ' · Tokenizer' : ''} 브라우저 로컬 캐시 적재됨 — 바로 512×512 실사 생성이 실행됩니다.
                </span>
                <span className="text-[11px] text-emerald-300/80">
                  출처: Hugging Face{' '}
                  <a
                    href={DEFAULT_HF_SDXS_REPO_URL}
                    target="_blank"
                    rel="noreferrer"
                    className="underline hover:text-emerald-200"
                  >
                    {DEFAULT_HF_SDXS_REPO}
                  </a>{' '}
                  (Open RAIL++-M)
                </span>
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2.5">
                  <div className="space-y-1 flex-1 min-w-[240px]">
                    <div>
                      <strong>실사 생성 안내 (Hugging Face Hub 원격 모델 1회 다운로드 필요):</strong>{' '}
                      <span className="mono-num text-[11px] opacity-90">
                        [CLIP:{opfsStatus.hasClip ? 'OK' : '없음'} · UNet:{opfsStatus.hasUnet ? 'OK' : '없음'} · VAE:{opfsStatus.hasVae ? 'OK' : '없음'}]
                      </span>
                    </div>
                    <p className="text-[11px] text-amber-200/85 leading-relaxed">
                      이 웹앱은 서드파티 대형 가중치를 Git 저장소에 포함하지 않습니다. 우측 버튼으로{' '}
                      <a
                        href={DEFAULT_HF_SDXS_REPO_URL}
                        target="_blank"
                        rel="noreferrer"
                        className="underline font-medium text-amber-100 hover:text-white"
                      >
                        Hugging Face ({DEFAULT_HF_SDXS_REPO})
                      </a>
                      에서 <strong>SDXS-512-0.9 q4f16 (~692 MB, CreativeML Open RAIL++-M)</strong>을 브라우저 OPFS로 1회 받아 캐시하면, 이후 새로고침해도 512×512 실사가 바로 생성됩니다. *(직접 변환한 파일·커스텀 HF 업로드도 <strong>기기 · OPFS</strong> 탭에서 지원합니다.)*
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={downloadingHf || running}
                    onClick={handleOneClickHfDownload}
                    className="shrink-0 inline-flex items-center gap-1.5 rounded-xl bg-cyan-400 px-3.5 py-2 text-xs font-bold text-slate-950 hover:bg-cyan-300 disabled:opacity-50 cursor-pointer shadow-md shadow-cyan-500/20"
                  >
                    <CloudDownload className="w-4 h-4" />
                    {downloadingHf ? `다운로드 중 (${hfDownloadPct}%)` : 'Hugging Face에서 실사 모델 받기 (692 MB)'}
                  </button>
                </div>
                {hfDownloadText && (
                  <div className="space-y-1">
                    <div className="h-1.5 w-full rounded-full bg-slate-900 overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-200"
                        style={{ width: `${hfDownloadPct}%` }}
                      />
                    </div>
                    <div className="text-[11px] mono-num text-cyan-200">{hfDownloadText}</div>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {/* Responsive Horizontal/Vertical Node Graph */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 relative">
          {(nodes.length > 0
            ? nodes
            : ([
                { id: 'slm_director', label: '1. SLM Prompt Director', state: 'idle', detail: 'q4f16 WebGPU (옵션)', elapsedMs: 0, peakGpuMB: 0, afterTeardownGpuMB: 0, cacheKey: '-' },
                { id: 'clip_encode', label: '2. CLIP Text Encode', state: 'idle', detail: '77-token BOS/EOS', elapsedMs: 0, peakGpuMB: 0, afterTeardownGpuMB: 0, cacheKey: '-' },
                { id: 'ksampler_denoiser', label: `3. KSampler (${config.diffusionBackbone})`, state: 'idle', detail: `${config.steps}-step Euler`, elapsedMs: 0, peakGpuMB: 0, afterTeardownGpuMB: 0, cacheKey: '-' },
                { id: 'vae_decode', label: `4. VAE Decode (${config.vaeMode})`, state: 'idle', detail: config.vaeMode === 'tiled-vae' ? `Tile ${config.tileSize} / Overlap ${config.tileOverlap}` : 'Single-pass', elapsedMs: 0, peakGpuMB: 0, afterTeardownGpuMB: 0, cacheKey: '-' },
              ] as DagNodeStatus[])
          ).map((node, idx) => (
            <div key={node.id} className="relative flex items-stretch">
              <div className="w-full rounded-xl border border-slate-700/80 bg-slate-950/90 p-3 flex flex-col justify-between shadow-md">
                <div>
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                      Node {idx + 1}
                    </span>
                    <span className={`rounded-md border px-1.5 py-0.5 text-[10px] font-semibold uppercase ${stateBadge(node.state)}`}>
                      {node.state}
                    </span>
                  </div>
                  <div className="text-xs font-semibold text-white mb-1">{node.label}</div>
                  <div className="text-[11px] text-slate-400 leading-snug">{node.detail}</div>
                </div>
                <div className="mt-2.5 pt-2 border-t border-slate-800/80 flex items-center justify-between text-[10px] mono-num text-slate-400">
                  <span>Peak: <strong className="text-cyan-300">{node.peakGpuMB} MB</strong></span>
                  <span>{node.elapsedMs} ms</span>
                </div>
              </div>
              {idx < 3 && (
                <div className="hidden md:flex items-center -mr-2.5 ml-0.5 z-10 text-cyan-500/70">
                  <ArrowRight className="w-4 h-4" />
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Controls + Output Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Controls Panel */}
        <div className="lg:col-span-5 glass-panel rounded-2xl p-4 space-y-3">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
              <label className="text-xs font-medium text-slate-300">프롬프트 (Prompt)</label>
              <div className="flex items-center gap-1.5">
                <label className="inline-flex items-center gap-1.5 rounded-lg bg-slate-950 border border-slate-700 px-2 py-0.5 text-[11px] mono-num text-slate-300">
                  <span className="text-slate-400">Seed</span>
                  <input
                    type="text"
                    inputMode="numeric"
                    pattern="[0-9]*"
                    aria-label="Seed"
                    disabled={running}
                    value={seedText}
                    onChange={(e) => {
                      const digits = e.target.value.replace(/[^0-9]/g, '').slice(0, 10);
                      setSeedText(digits);
                      if (digits !== '') {
                        const parsed = Math.min(2147483647, Number(digits));
                        setConfig((c) => ({ ...c, seed: parsed }));
                      }
                    }}
                    onBlur={() => {
                      if (seedText === '') {
                        applySeed(config.seed);
                      }
                    }}
                    className="w-20 bg-transparent text-right text-cyan-200 focus:outline-none"
                  />
                </label>
                <button
                  type="button"
                  disabled={running}
                  onClick={() => applySeed(Math.floor(Math.random() * 999999))}
                  title="랜덤 시드 뽑기 (실행 안 함)"
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300 hover:border-cyan-400/60 hover:text-cyan-200 disabled:opacity-50 cursor-pointer"
                >
                  <Dices className="w-3.5 h-3.5" />
                  랜덤
                </button>
              </div>
            </div>
            <textarea
              rows={3}
              disabled={running}
              value={config.prompt}
              onChange={(e) => setConfig((c) => ({ ...c, prompt: e.target.value }))}
              className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            />
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {PROMPT_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  disabled={running}
                  onClick={() => {
                    setSeedText(String(preset.seed));
                    setConfig((c) => ({ ...c, prompt: preset.prompt, seed: preset.seed }));
                  }}
                  className="rounded-lg border border-slate-700/90 bg-slate-900/80 px-2 py-0.5 text-[11px] text-slate-300 hover:border-cyan-400/60 hover:text-cyan-200 disabled:opacity-50 cursor-pointer"
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          {/* SLM Toggle */}
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-2">
            <label className="flex items-center justify-between cursor-pointer">
              <span className="text-xs font-medium text-slate-200 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-violet-400" />
                Stage 1: 온디바이스 WebGPU SLM 프롬프트 확장
              </span>
              <input
                type="checkbox"
                disabled={running}
                checked={config.enableSlmDirector}
                onChange={(e) => setConfig((c) => ({ ...c, enableSlmDirector: e.target.checked }))}
                className="accent-cyan-400 w-4 h-4"
              />
            </label>
            {config.enableSlmDirector && (
              <>
                <select
                  disabled={running}
                  value={config.slmModelId}
                  onChange={(e) => setConfig((c) => ({ ...c, slmModelId: e.target.value }))}
                  className="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200"
                >
                  {VERIFIED_SLM_MODELS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
                {isTightBindingGpu && selectedSlmMeta?.highVocabBindingRisk && (
                  <p className="rounded-lg border border-amber-500/40 bg-amber-950/40 px-2.5 py-1.5 text-[11px] text-amber-200">
                    현재 GPU <code>maxStorageBufferBindingSize ≤ 128 MB</code> 환경에서는 대형 어휘(262K/152K) SLM이 단일 버퍼 한계로 폴백될 수 있습니다. <strong>SmolLM2 360M/135M Instruct</strong>를 권장합니다.
                  </p>
                )}
              </>
            )}
            <p className="text-[11px] text-slate-400">
              활성화 시 Hugging Face `onnx-community` q4f16 SLM을 일회용 Worker에서 실행 후 즉시 `worker.terminate()`로 VRAM을 0 MB로 비우고 CLIP/UNet으로 넘어갑니다.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <label>
              <span className="text-slate-400 block mb-1">메모리 오케스트레이션 정책</span>
              <select
                disabled={running}
                value={config.policy}
                onChange={(e) => setConfig((c) => ({ ...c, policy: e.target.value as MemoryPolicy }))}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-slate-100"
              >
                <option value="C">Policy C (일회용 Worker · 추천)</option>
                <option value="B">Policy B (device.destroy)</option>
                <option value="A">Policy A (공유 Device · 대조군)</option>
              </select>
            </label>
            <label>
              <span className="text-slate-400 block mb-1">Diffusion 백본</span>
              <select
                disabled={running}
                value={config.diffusionBackbone}
                onChange={(e) =>
                  setConfig((c) => ({
                    ...c,
                    diffusionBackbone: e.target.value as 'sdxs-512-0.9' | 'sd-turbo',
                  }))
                }
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-slate-100"
              >
                <option value="sdxs-512-0.9">SDXS-512-0.9 (1-step 추천)</option>
                <option value="sd-turbo">SD-Turbo (1–4 step)</option>
              </select>
            </label>
            <label>
              <span className="text-slate-400 block mb-1">VAE 디코더 전략</span>
              <select
                disabled={running}
                value={config.vaeMode}
                onChange={(e) => setConfig((c) => ({ ...c, vaeMode: e.target.value as VaeDecodeMode }))}
                className="w-full rounded-lg bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-slate-100"
              >
                <option value="taesd">TAESD (초경량 ~4MB · 최고속)</option>
                <option value="tiled-vae">Tiled VAE (오버랩 타일 · 메모리 절감)</option>
                <option value="full-vae">Full Untiled VAE (고피크 대조군)</option>
              </select>
            </label>
            <label>
              <span className="text-slate-400 block mb-1">해상도 / 스텝</span>
              <div className="flex gap-1.5">
                <select
                  disabled={running}
                  value={config.resolution}
                  onChange={(e) => setConfig((c) => ({ ...c, resolution: Number(e.target.value) }))}
                  className="w-1/2 rounded-lg bg-slate-950 border border-slate-700 px-2 py-1.5 mono-num text-slate-100"
                >
                  <option value={256}>256²</option>
                  <option value={512}>512²</option>
                </select>
                <input
                  type="number"
                  min={1}
                  max={4}
                  disabled={running}
                  value={config.steps}
                  onChange={(e) => setConfig((c) => ({ ...c, steps: Math.max(1, Math.min(4, Number(e.target.value) || 1)) }))}
                  className="w-1/2 rounded-lg bg-slate-950 border border-slate-700 px-2 py-1.5 mono-num text-slate-100"
                />
              </div>
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <button
              type="button"
              disabled={running}
              onClick={() => runDag()}
              className="flex-1 inline-flex items-center justify-center gap-2 rounded-xl bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50 cursor-pointer"
            >
              <Play className="w-4 h-4 fill-current" />
              Queue Prompt (DAG 실행)
            </button>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={running}
              onClick={rerunWithNewSeed}
              className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl border border-violet-500/40 bg-violet-500/10 px-3 py-1.5 text-xs text-violet-200 hover:bg-violet-500/20 disabled:opacity-50 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              시드만 변경 (상위 노드 캐시 히트)
            </button>
            <button
              type="button"
              disabled={running}
              onClick={rerunVaeToggle}
              className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-200 hover:bg-amber-500/20 disabled:opacity-50 cursor-pointer"
            >
              <Cpu className="w-3.5 h-3.5" />
              TAESD ↔ Tiled VAE 전환 (UNet 캐시)
            </button>
            <button
              type="button"
              disabled={running}
              onClick={() => {
                clearDagArtifactCache();
                setSummary(null);
              }}
              className="inline-flex items-center justify-center gap-1 rounded-xl border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300 hover:text-rose-300 cursor-pointer"
              title="DAG 캐시 비우기"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>

          {errorMsg && (
            <div className="rounded-xl bg-rose-950/70 border border-rose-500/40 p-2.5 text-xs text-rose-200">
              {errorMsg}
            </div>
          )}
        </div>

        {/* Output & Telemetry Preview */}
        <div className="lg:col-span-7 space-y-3">
          <div className="glass-panel rounded-2xl p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <span className="text-sm font-semibold text-white flex items-center gap-1.5">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                생성 출력 &amp; 스테이지 프로파일
              </span>
              {summary && (
                <div className="flex items-center gap-2">
                  <span className="mono-num text-[11px] text-cyan-300">
                    Total {summary.totalMs} ms · Peak {summary.peakGpuMB} MB · Residual {summary.endResidualGpuMB} MB · {summary.tileCount} tile(s)
                  </span>
                  {summary.imageDataUrl && (
                    <a
                      href={summary.imageDataUrl}
                      download={`webcomfy-${config.seed}.png`}
                      className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2 py-0.5 text-[11px] text-cyan-200 hover:bg-cyan-500/20"
                    >
                      <Download className="w-3 h-3" /> PNG
                    </a>
                  )}
                </div>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-start">
              <div className="aspect-square rounded-xl border border-slate-800 bg-slate-950/90 flex items-center justify-center overflow-hidden">
                {summary?.imageDataUrl ? (
                  <img
                    src={summary.imageDataUrl}
                    alt="WebComfy Output"
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <div className="p-6 text-center text-xs text-slate-500">
                    Queue Prompt를 누르면 4-노드 WebGPU DAG가 순차 실행되어 결과가 여기에 렌더링됩니다.
                  </div>
                )}
              </div>

              <div className="space-y-2.5 text-xs">
                <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-3">
                  <div className="text-[11px] text-slate-400 mb-1">확장된 최종 프롬프트 (Stage 1 Output)</div>
                  <div className="text-slate-200 leading-relaxed break-words">
                    {summary?.expandedPrompt || config.prompt}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-3">
                  <div className="text-[11px] text-slate-400 mb-1">실행 백엔드 모드</div>
                  <div className="text-cyan-200 leading-relaxed">
                    {summary?.note ||
                      '기본 오프라인 모드에서는 실제 WebGPU ONNX 메모리/타일링 워크로드를 실행하며, Tab 4(OPFS)에 Colab 변환 SDXS/TAESD ONNX를 임포트하면 자동으로 실사 가중치로 전환됩니다.'}
                  </div>
                </div>
              </div>
            </div>
          </div>

          <VramTimelineChart
            samples={timeline}
            title="DAG 4-노드 실시간 WebGPU 버퍼 점유 타임라인"
            accentColor="#34d399"
            height={152}
          />
        </div>
      </div>
    </div>
  );
};
