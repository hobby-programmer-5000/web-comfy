import React, { useEffect, useState } from 'react';
import { Activity, Cpu, Flame, HardDrive, Layers, Smartphone } from 'lucide-react';
import type { HardwareProfile } from './types/webcomfy';
import { probeHardwareProfile } from './engine/webgpuProbe';
import { PolicyBenchmarkTab } from './components/PolicyBenchmarkTab';
import { DagStudioTab } from './components/DagStudioTab';
import { WgslKernelLabTab } from './components/WgslKernelLabTab';
import { DeviceOpfsTab } from './components/DeviceOpfsTab';

type TabId = 'dag' | 'benchmark' | 'wgsl' | 'device';

const TABS: Array<{ id: TabId; label: string; shortLabel: string; icon: React.ReactNode }> = [
  { id: 'dag', label: 'WebComfy DAG 스튜디오', shortLabel: 'DAG 스튜디오', icon: <Layers className="w-4 h-4" /> },
  { id: 'benchmark', label: 'Policy A/B/C 메모리 실측', shortLabel: 'Policy 벤치', icon: <Activity className="w-4 h-4" /> },
  { id: 'wgsl', label: 'WGSL 커널 랩', shortLabel: 'WGSL 랩', icon: <Flame className="w-4 h-4" /> },
  { id: 'device', label: '기기 진단 · OPFS', shortLabel: '기기 · OPFS', icon: <HardDrive className="w-4 h-4" /> },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('benchmark');
  const [profile, setProfile] = useState<HardwareProfile | null>(null);

  const loadProfile = async () => {
    const p = await probeHardwareProfile();
    setProfile(p);
  };

  useEffect(() => {
    void loadProfile();
  }, []);

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100 flex flex-col">
      {/* Top Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#090d16]/90 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-3 sm:px-5 py-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-400 to-emerald-500 flex items-center justify-center text-slate-950 font-black text-sm shadow-lg shadow-cyan-500/20">
              WC
            </div>
            <div>
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-white flex items-center gap-1.5">
                WebComfy Mobile
                <span className="rounded-md bg-cyan-500/15 border border-cyan-500/30 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-300">
                  WebGPU Research Lab
                </span>
              </h1>
              <p className="text-[11px] text-slate-400">
                모바일 브라우저 WebGPU · DAG 메모리 오케스트레이션(OPFS + Ephemeral Worker) · SLM+SDXS/TAESD
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-[11px] mono-num">
            {profile ? (
              <>
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 border ${
                    profile.hasWebGPU
                      ? 'bg-emerald-500/10 border-emerald-500/35 text-emerald-300'
                      : 'bg-amber-500/10 border-amber-500/35 text-amber-300'
                  }`}
                >
                  <Cpu className="w-3 h-3" />
                  {profile.hasWebGPU ? 'WebGPU READY' : 'WASM FALLBACK'}
                </span>
                <span className="hidden sm:inline-flex items-center gap-1 rounded-full px-2.5 py-1 border border-slate-700 bg-slate-900 text-slate-300">
                  <Smartphone className="w-3 h-3 text-cyan-400" />
                  Chunk ≤ {profile.mobileBudget.safeChunkMB}MB · f16:{profile.features.shaderF16 ? 'ON' : 'OFF'}
                </span>
              </>
            ) : (
              <span className="text-slate-500">Probing GPU...</span>
            )}
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="max-w-6xl mx-auto px-3 sm:px-5 pb-2 flex gap-1.5 overflow-x-auto">
          {TABS.map((t) => {
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setActiveTab(t.id)}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/50'
                    : 'bg-slate-900/60 text-slate-400 border border-slate-800 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                {t.icon}
                <span className="sm:hidden">{t.shortLabel}</span>
                <span className="hidden sm:inline">{t.label}</span>
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-3 sm:px-5 py-4">
        {activeTab === 'dag' && <DagStudioTab profile={profile} />}
        {activeTab === 'benchmark' && <PolicyBenchmarkTab />}
        {activeTab === 'wgsl' && <WgslKernelLabTab />}
        {activeTab === 'device' && (
          <DeviceOpfsTab profile={profile} onRefreshProfile={() => void loadProfile()} />
        )}
      </main>

      <footer className="border-t border-slate-800/70 py-3 px-4 text-center text-[11px] text-slate-500">
        WebComfy Mobile · Apache-2.0 · Zero-install Mobile WebGPU DAG Orchestration &amp; SLM/Diffusion Optimization Lab
      </footer>
    </div>
  );
}
