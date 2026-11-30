import React, { useState } from 'react';
import { CheckCircle2, Cpu, Flame, Gauge, Play, XCircle } from 'lucide-react';
import type { WgslDispatchBenchResult, WgslFusedLoraBenchResult } from '../types/webcomfy';
import { runWgslDispatchBenchmark, runWgslFusedW4LoraBenchmark } from '../engine/wgslLab';

export const WgslKernelLabTab: React.FC = () => {
  const [runningDispatch, setRunningDispatch] = useState(false);
  const [dispatchRes, setDispatchRes] = useState<WgslDispatchBenchResult | null>(null);
  const [dispatchErr, setDispatchErr] = useState<string | null>(null);

  const [dimSize, setDimSize] = useState<number>(512);
  const [rank, setRank] = useState<number>(16);
  const [runningLora, setRunningLora] = useState(false);
  const [loraRes, setLoraRes] = useState<WgslFusedLoraBenchResult | null>(null);
  const [loraErr, setLoraErr] = useState<string | null>(null);

  const handleDispatchRun = async () => {
    setRunningDispatch(true);
    setDispatchErr(null);
    try {
      const res = await runWgslDispatchBenchmark();
      setDispatchRes(res);
    } catch (err) {
      setDispatchErr(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningDispatch(false);
    }
  };

  const handleLoraRun = async () => {
    setRunningLora(true);
    setLoraErr(null);
    try {
      const res = await runWgslFusedW4LoraBenchmark({
        M: 16,
        K: dimSize,
        N: dimSize,
        rank,
        iterations: 12,
      });
      setLoraRes(res);
    } catch (err) {
      setLoraErr(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningLora(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      {/* Experiment 1: Sequential Dispatch Overhead */}
      <div className="glass-panel rounded-2xl p-4 space-y-3">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Gauge className="w-4 h-4 text-cyan-400" />
              WGSL 순차 디스패치 오버헤드 프로파일러
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Maczan (`arXiv:2604.02344`, `arXiv:2608.08730`) 측정법 구현: 단일 submit 동기화 왜곡(Naive)과 연속 100–1000회 디스패치의 순수 한계 비용(µs/dispatch)을 현재 기기 GPU에서 실측합니다.
            </p>
          </div>
        </div>

        <button
          type="button"
          disabled={runningDispatch}
          onClick={handleDispatchRun}
          className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50 cursor-pointer"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          {runningDispatch ? 'WebGPU 디스패치 측정 중...' : '디스패치 오버헤드 실측 실행'}
        </button>

        {dispatchErr && (
          <div className="rounded-xl bg-rose-950/70 border border-rose-500/40 p-2.5 text-xs text-rose-200">
            {dispatchErr}
          </div>
        )}

        {dispatchRes && (
          <div className="space-y-3">
            <div className="grid grid-cols-3 gap-2 text-xs mono-num">
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">순수 한계 비용</div>
                <div className="text-base font-bold text-cyan-300">{dispatchRes.marginalUsPerDispatch} µs</div>
                <div className="text-[10px] text-slate-500">per dispatch</div>
              </div>
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Naive 단일 Sync</div>
                <div className="text-base font-bold text-amber-300">{dispatchRes.naiveSingleOpUs} µs</div>
                <div className="text-[10px] text-slate-500">sync-inflated</div>
              </div>
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">왜곡 배율</div>
                <div className="text-base font-bold text-rose-300">{dispatchRes.overestimationFactor}×</div>
                <div className="text-[10px] text-slate-500">naive / marginal</div>
              </div>
            </div>

            <div className="rounded-xl bg-slate-950/75 border border-slate-800 p-3 text-xs mono-num">
              <div className="text-slate-400 mb-1.5 font-sans">
                배치 횟수별 실측 Wall Time ({dispatchRes.backendLabel})
              </div>
              <div className="grid grid-cols-4 gap-2">
                {dispatchRes.counts.map((c, idx) => (
                  <div key={c} className="rounded-lg bg-slate-900/90 p-2 text-center border border-slate-800">
                    <div className="text-[10px] text-slate-400">{c} dispatches</div>
                    <div className="text-cyan-200 font-semibold">{dispatchRes.wallMsByCount[idx]} ms</div>
                  </div>
                ))}
              </div>
              <p className="mt-2 font-sans text-[11px] text-slate-400">
                참고 문헌 기준치: Vulkan 24–36 µs/dispatch, Metal 32–71 µs/dispatch (`arXiv:2608.08730`). 디스패치 수가 많은 미융합 그래프는 배치=1에서 심각한 병목을 유발합니다.
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Experiment 2: Fused W4A16 + FP16 LoRA (SVDQuant Pattern) */}
      <div className="glass-panel rounded-2xl p-4 space-y-3">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Flame className="w-4 h-4 text-amber-400" />
            Fused `W4A16 + LoRA` (SVDQuant 패턴) WGSL 커널 벤치마크
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            4-bit 블록 양자화 기본 가중치 + 저랭크 LoRA/SVD 이상치 브랜치(Y = X·dequant(W₄) + (X·A)·B)를 미융합(4 dispatches/layer) vs 레지스터 융합(2 dispatches/layer) WGSL 커널로 실행하고 CPU 정밀 참조값과 수치 오차를 검증합니다.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="flex items-center gap-1.5 rounded-lg bg-slate-950 border border-slate-800 px-2.5 py-1.5">
            <span className="text-slate-400">행렬 K=N</span>
            <select
              disabled={runningLora}
              value={dimSize}
              onChange={(e) => setDimSize(Number(e.target.value))}
              className="bg-transparent mono-num text-slate-100 focus:outline-none"
            >
              <option value={256} className="bg-slate-900">256</option>
              <option value={512} className="bg-slate-900">512</option>
              <option value={768} className="bg-slate-900">768</option>
              <option value={1024} className="bg-slate-900">1024</option>
            </select>
          </label>
          <label className="flex items-center gap-1.5 rounded-lg bg-slate-950 border border-slate-800 px-2.5 py-1.5">
            <span className="text-slate-400">LoRA Rank r</span>
            <select
              disabled={runningLora}
              value={rank}
              onChange={(e) => setRank(Number(e.target.value))}
              className="bg-transparent mono-num text-slate-100 focus:outline-none"
            >
              <option value={8} className="bg-slate-900">8</option>
              <option value={16} className="bg-slate-900">16</option>
              <option value={32} className="bg-slate-900">32</option>
            </select>
          </label>

          <button
            type="button"
            disabled={runningLora}
            onClick={handleLoraRun}
            className="inline-flex items-center gap-2 rounded-xl bg-amber-400 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-amber-300 disabled:opacity-50 cursor-pointer"
          >
            <Cpu className="w-3.5 h-3.5" />
            {runningLora ? 'WGSL 커널 실행 중...' : 'Unfused vs Fused 실측'}
          </button>
        </div>

        {loraErr && (
          <div className="rounded-xl bg-rose-950/70 border border-rose-500/40 p-2.5 text-xs text-rose-200">
            {loraErr}
          </div>
        )}

        {loraRes && (
          <div className="space-y-3">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs mono-num">
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Unfused (4/iter)</div>
                <div className="text-sm font-bold text-rose-300">{loraRes.unfusedMs} ms</div>
              </div>
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Fused (2/iter)</div>
                <div className="text-sm font-bold text-emerald-300">{loraRes.fusedMs} ms</div>
              </div>
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">Speedup</div>
                <div className="text-sm font-bold text-cyan-300">{loraRes.speedup}×</div>
              </div>
              <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5">
                <div className="text-[10px] text-slate-400">W4 압축비 vs FP16</div>
                <div className="text-sm font-bold text-amber-300">{loraRes.weightCompressionRatio}×</div>
              </div>
            </div>

            <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-3 text-xs space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-slate-300 font-medium">CPU 참조값 수치 정합성 검증</span>
                {loraRes.parityPassed ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 border border-emerald-500/40 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                    <CheckCircle2 className="w-3.5 h-3.5" /> PASS ({loraRes.usedF16 ? 'shader-f16' : 'f32'})
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/15 border border-rose-500/40 px-2 py-0.5 text-[11px] font-semibold text-rose-300">
                    <XCircle className="w-3.5 h-3.5" /> FAIL
                  </span>
                )}
              </div>
              <div className="mono-num text-[11px] text-slate-400 flex flex-wrap gap-4">
                <span>MaxAbsErr(Unfused): {loraRes.maxAbsErrorUnfused}</span>
                <span>MaxAbsErr(Fused): {loraRes.maxAbsErrorFused}</span>
                <span>Dispatches: {loraRes.unfusedDispatches} → {loraRes.fusedDispatches}</span>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
