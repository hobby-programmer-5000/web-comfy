import React, { useState } from 'react';
import { Activity, Download, Play, ShieldAlert, ShieldCheck, Zap } from 'lucide-react';
import type {
  MemoryPolicy,
  PolicyBenchmarkConfig,
  PolicyBenchmarkReport,
  VramTelemetrySample,
} from '../types/webcomfy';
import { runPolicyBenchmark } from '../engine/dagScheduler';
import { VramTimelineChart } from './VramTimelineChart';

const POLICY_META: Record<
  MemoryPolicy,
  { badge: string; shortTitle: string; desc: string; color: string }
> = {
  A: {
    badge: 'Baseline (Leak Risk)',
    shortTitle: 'Policy A · Naive Shared Device',
    desc: '단일 Worker + 공유 GPUDevice에서 session.release()만 호출 (상주 Anchor 세션으로 ORT Web #34237 재현)',
    color: '#fb7185',
  },
  B: {
    badge: 'GPU Teardown',
    shortTitle: 'Policy B · Explicit device.destroy()',
    desc: '단일 Worker 유지 + 스테이지 종료마다 session.release() 후 device.destroy()로 GPU VRAM 즉시 회수 (WASM 힙 잔류 비교)',
    color: '#fbbf24',
  },
  C: {
    badge: 'Recommended (Mobile)',
    shortTitle: 'Policy C · Ephemeral Worker + OPFS',
    desc: '스테이지별 일회용 Dedicated Worker + OPFS SyncAccessHandle 청크 스트리밍 + device.destroy() + worker.terminate()',
    color: '#34d399',
  },
};

export const PolicyBenchmarkTab: React.FC = () => {
  const [config, setConfig] = useState<PolicyBenchmarkConfig>({
    stagesCount: 4,
    weightMBPerStage: 32,
    iterations: 1,
    chunkSizeMB: 16,
    cooldownMs: 40,
    keepAnchorSessionInPolicyA: true,
  });

  const [running, setRunning] = useState(false);
  const [statusText, setStatusText] = useState('대기 중 — 아래 버튼으로 Policy A / B / C 실측 비교를 시작하세요.');
  const [liveTimeline, setLiveTimeline] = useState<VramTelemetrySample[]>([]);
  const [reports, setReports] = useState<Partial<Record<MemoryPolicy, PolicyBenchmarkReport>>>({});
  const [activeChartPolicy, setActiveChartPolicy] = useState<MemoryPolicy>('C');

  const runSingle = async (policy: MemoryPolicy) => {
    setRunning(true);
    setActiveChartPolicy(policy);
    setLiveTimeline([]);
    try {
      const rep = await runPolicyBenchmark(policy, config, (msg, partial) => {
        setStatusText(msg);
        setLiveTimeline(partial);
      });
      setReports((prev) => ({ ...prev, [policy]: rep }));
      setLiveTimeline(rep.timeline);
      setStatusText(
        `Policy ${policy} 완료 (${rep.backendUsed.toUpperCase()}) · Peak ${rep.peakGpuMB} MB · End Residual ${rep.endResidualGpuMB} MB · ${rep.totalTimeMs} ms`,
      );
    } catch (err) {
      setStatusText(`Policy ${policy} 오류: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setRunning(false);
    }
  };

  const runAllComparison = async () => {
    setRunning(true);
    setReports({});
    try {
      for (const p of ['A', 'B', 'C'] as MemoryPolicy[]) {
        setActiveChartPolicy(p);
        setLiveTimeline([]);
        const rep = await runPolicyBenchmark(p, config, (msg, partial) => {
          setStatusText(msg);
          setLiveTimeline(partial);
        });
        setReports((prev) => ({ ...prev, [p]: rep }));
        setLiveTimeline(rep.timeline);
      }
      setStatusText('Policy A → B → C 전수 비교 벤치마크 완료! 아래 표와 타임라인에서 차이를 확인하세요.');
    } finally {
      setRunning(false);
    }
  };

  const exportJson = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      userAgent: navigator.userAgent,
      config,
      reports,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `webcomfy-policy-benchmark-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const shownReport = reports[activeChartPolicy];
  const shownTimeline = running ? liveTimeline : shownReport?.timeline || liveTimeline;

  return (
    <div className="space-y-4">
      {/* Configuration & Quick Presets */}
      <div className="glass-panel rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Activity className="w-4 h-4 text-cyan-400" />
              DAG 메모리 오케스트레이션 실측 벤치마크 (Real `onnxruntime-web` WebGPU)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              실제 외부 가중치(`.onnx.data`)를 OPFS에 저장한 뒤 `onnxruntime-web` WebGPU EP로 4-스테이지 DAG를 실행해 Policy A / B / C의 VRAM 누수·회수·오버헤드를 실측합니다.
            </p>
          </div>

          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              disabled={running}
              onClick={() =>
                setConfig((c) => ({ ...c, stagesCount: 4, weightMBPerStage: 16, iterations: 1, chunkSizeMB: 16 }))
              }
              className="rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-xs text-slate-300 hover:border-cyan-500/60 hover:text-cyan-200 disabled:opacity-50"
            >
              모바일 안전 (4×16MB)
            </button>
            <button
              type="button"
              disabled={running}
              onClick={() =>
                setConfig((c) => ({ ...c, stagesCount: 4, weightMBPerStage: 32, iterations: 1, chunkSizeMB: 16 }))
              }
              className="rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-xs text-slate-300 hover:border-cyan-500/60 hover:text-cyan-200 disabled:opacity-50"
            >
              표준 비교 (4×32MB)
            </button>
            <button
              type="button"
              disabled={running}
              onClick={() =>
                setConfig((c) => ({ ...c, stagesCount: 4, weightMBPerStage: 64, iterations: 1, chunkSizeMB: 32 }))
              }
              className="rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-xs text-slate-300 hover:border-cyan-500/60 hover:text-cyan-200 disabled:opacity-50"
            >
              고부하 샤드 (4×64MB)
            </button>
            <button
              type="button"
              disabled={running}
              onClick={() =>
                setConfig((c) => ({ ...c, stagesCount: 4, weightMBPerStage: 32, iterations: 2, chunkSizeMB: 16 }))
              }
              className="rounded-lg border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-xs text-slate-300 hover:border-cyan-500/60 hover:text-cyan-200 disabled:opacity-50"
            >
              반복 누수 테스트 (2회×4×32MB)
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 mb-4 text-xs">
          <label className="rounded-xl bg-slate-900/70 border border-slate-800 p-2.5">
            <span className="text-slate-400 block mb-1">스테이지 수</span>
            <input
              type="number"
              min={2}
              max={6}
              disabled={running}
              value={config.stagesCount}
              onChange={(e) => setConfig((c) => ({ ...c, stagesCount: Math.max(2, Math.min(6, Number(e.target.value) || 4)) }))}
              className="w-full rounded bg-slate-950 border border-slate-700 px-2 py-1 mono-num text-slate-100"
            />
          </label>
          <label className="rounded-xl bg-slate-900/70 border border-slate-800 p-2.5">
            <span className="text-slate-400 block mb-1">스테이지 가중치 (MB)</span>
            <select
              disabled={running}
              value={config.weightMBPerStage}
              onChange={(e) => setConfig((c) => ({ ...c, weightMBPerStage: Number(e.target.value) }))}
              className="w-full rounded bg-slate-950 border border-slate-700 px-2 py-1 mono-num text-slate-100"
            >
              {[8, 16, 32, 64, 96, 128].map((mb) => (
                <option key={mb} value={mb}>
                  {mb} MB
                </option>
              ))}
            </select>
          </label>
          <label className="rounded-xl bg-slate-900/70 border border-slate-800 p-2.5">
            <span className="text-slate-400 block mb-1">반복 횟수</span>
            <select
              disabled={running}
              value={config.iterations}
              onChange={(e) => setConfig((c) => ({ ...c, iterations: Number(e.target.value) }))}
              className="w-full rounded bg-slate-950 border border-slate-700 px-2 py-1 mono-num text-slate-100"
            >
              {[1, 2, 3].map((it) => (
                <option key={it} value={it}>
                  {it}회
                </option>
              ))}
            </select>
          </label>
          <label className="rounded-xl bg-slate-900/70 border border-slate-800 p-2.5">
            <span className="text-slate-400 block mb-1">OPFS 청크 (MB)</span>
            <select
              disabled={running}
              value={config.chunkSizeMB}
              onChange={(e) => setConfig((c) => ({ ...c, chunkSizeMB: Number(e.target.value) }))}
              className="w-full rounded bg-slate-950 border border-slate-700 px-2 py-1 mono-num text-slate-100"
            >
              {[8, 16, 32, 64].map((mb) => (
                <option key={mb} value={mb}>
                  {mb} MB
                </option>
              ))}
            </select>
          </label>
          <label className="rounded-xl bg-slate-900/70 border border-slate-800 p-2.5">
            <span className="text-slate-400 block mb-1">드라이버 쿨다운 (ms)</span>
            <input
              type="number"
              min={0}
              max={500}
              step={10}
              disabled={running}
              value={config.cooldownMs}
              onChange={(e) => setConfig((c) => ({ ...c, cooldownMs: Math.max(0, Math.min(500, Number(e.target.value) || 0)) }))}
              className="w-full rounded bg-slate-950 border border-slate-700 px-2 py-1 mono-num text-slate-100"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={running}
            onClick={runAllComparison}
            className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50 cursor-pointer"
          >
            <Play className="w-4 h-4 fill-current" />
            Policy A → B → C 전수 비교 실행
          </button>

          {(['A', 'B', 'C'] as MemoryPolicy[]).map((p) => (
            <button
              key={p}
              type="button"
              disabled={running}
              onClick={() => runSingle(p)}
              className="rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:border-cyan-400/60 disabled:opacity-50 cursor-pointer"
            >
              Policy {p} 단독 실행
            </button>
          ))}

          {Object.keys(reports).length > 0 && (
            <button
              type="button"
              onClick={exportJson}
              className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              실측 JSON 내보내기
            </button>
          )}
        </div>

        <div className="mt-3 rounded-lg bg-slate-950/80 border border-slate-800 px-3 py-2 text-xs text-cyan-200/90 mono-num">
          {statusText}
        </div>
      </div>

      {/* Policy Comparison Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {(['A', 'B', 'C'] as MemoryPolicy[]).map((p) => {
          const meta = POLICY_META[p];
          const rep = reports[p];
          const isSelected = activeChartPolicy === p;
          return (
            <div
              key={p}
              onClick={() => setActiveChartPolicy(p)}
              className={`rounded-2xl p-4 border transition cursor-pointer ${
                isSelected
                  ? 'border-cyan-400/70 bg-slate-900/95 shadow-lg shadow-cyan-950/40'
                  : 'border-slate-800 bg-slate-900/60 hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <span className="text-sm font-semibold text-white">{meta.shortTitle}</span>
                <span
                  className="rounded-full px-2 py-0.5 text-[10px] font-semibold"
                  style={{ backgroundColor: `${meta.color}22`, color: meta.color }}
                >
                  {meta.badge}
                </span>
              </div>
              <p className="text-[11px] text-slate-400 mb-3 leading-relaxed">{meta.desc}</p>

              {rep ? (
                <div className="grid grid-cols-2 gap-2 text-xs mono-num">
                  <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800/80">
                    <div className="text-[10px] text-slate-400">Peak GPU Buffer</div>
                    <div className="text-sm font-bold text-cyan-300">{rep.peakGpuMB} MB</div>
                  </div>
                  <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800/80">
                    <div className="text-[10px] text-slate-400">End Residual GPU</div>
                    <div
                      className={`text-sm font-bold flex items-center gap-1 ${
                        rep.endResidualGpuMB > 1 ? 'text-rose-400' : 'text-emerald-400'
                      }`}
                    >
                      {rep.endResidualGpuMB > 1 ? (
                        <ShieldAlert className="w-3.5 h-3.5" />
                      ) : (
                        <ShieldCheck className="w-3.5 h-3.5" />
                      )}
                      {rep.endResidualGpuMB} MB
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800/80">
                    <div className="text-[10px] text-slate-400">Total E2E Time</div>
                    <div className="text-sm font-semibold text-slate-100">{rep.totalTimeMs} ms</div>
                  </div>
                  <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800/80">
                    <div className="text-[10px] text-slate-400">Peak JS Heap</div>
                    <div className="text-sm font-semibold text-slate-100">
                      {rep.peakJsHeapMB !== null ? `${rep.peakJsHeapMB} MB` : 'N/A (Safari)'}
                    </div>
                  </div>
                  {rep.oomOccurred && (
                    <div className="col-span-2 rounded-lg bg-rose-950/60 border border-rose-500/40 p-2 text-[11px] text-rose-200">
                      오류/중단 발생: {rep.errorMessage}
                    </div>
                  )}
                </div>
              ) : (
                <div className="rounded-lg bg-slate-950/50 border border-dashed border-slate-800 p-3 text-center text-[11px] text-slate-500">
                  아직 실행되지 않음
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Live / Selected VRAM Residency Chart */}
      <VramTimelineChart
        samples={shownTimeline}
        title={`Policy ${activeChartPolicy} 실시간 WebGPU 버퍼 점유 추이 (MB)`}
        accentColor={POLICY_META[activeChartPolicy].color}
      />

      {/* Detailed Stage Table */}
      {shownReport && shownReport.stages.length > 0 && (
        <div className="glass-panel rounded-2xl p-4 overflow-x-auto">
          <h3 className="text-sm font-semibold text-white mb-2 flex items-center gap-1.5">
            <Zap className="w-4 h-4 text-amber-400" />
            Policy {activeChartPolicy} 스테이지별 실측 세부 로그 ({shownReport.backendUsed.toUpperCase()})
          </h3>
          <table className="w-full text-left text-xs mono-num border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Stage</th>
                <th className="py-2 pr-3">Weight</th>
                <th className="py-2 pr-3">OPFS Read</th>
                <th className="py-2 pr-3">Init</th>
                <th className="py-2 pr-3">Infer</th>
                <th className="py-2 pr-3">Teardown</th>
                <th className="py-2 pr-3">Peak GPU</th>
                <th className="py-2 pr-3">Post-Release</th>
                <th className="py-2 pr-3">Post-Teardown</th>
                <th className="py-2">Checksum</th>
              </tr>
            </thead>
            <tbody>
              {shownReport.stages.map((st) => (
                <tr key={st.stageId} className="border-b border-slate-800/60 text-slate-200">
                  <td className="py-2 pr-3 font-sans font-medium text-white">{st.stageName}</td>
                  <td className="py-2 pr-3">{st.weightMB} MB</td>
                  <td className="py-2 pr-3 text-cyan-300">{st.opfsReadMs} ms</td>
                  <td className="py-2 pr-3">{st.sessionInitMs} ms</td>
                  <td className="py-2 pr-3">{st.inferenceMs} ms</td>
                  <td className="py-2 pr-3 text-amber-300">{st.teardownMs} ms</td>
                  <td className="py-2 pr-3 font-semibold">{st.peakGpuMB} MB</td>
                  <td className={`py-2 pr-3 ${st.afterReleaseGpuMB > 1 ? 'text-rose-400 font-semibold' : 'text-emerald-400'}`}>
                    {st.afterReleaseGpuMB} MB
                  </td>
                  <td className={`py-2 pr-3 ${st.afterTeardownGpuMB > 1 ? 'text-rose-400 font-semibold' : 'text-emerald-400'}`}>
                    {st.afterTeardownGpuMB} MB
                  </td>
                  <td className="py-2 text-slate-400">{st.checksum}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
