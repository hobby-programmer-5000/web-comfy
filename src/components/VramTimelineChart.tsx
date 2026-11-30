import React from 'react';
import type { VramTelemetrySample } from '../types/webcomfy';

interface Props {
  samples: VramTelemetrySample[];
  title?: string;
  accentColor?: string;
  height?: number;
}

export const VramTimelineChart: React.FC<Props> = ({
  samples,
  title = 'Tracked WebGPU Active Buffer Residency (MB)',
  accentColor = '#22d3ee',
  height = 176,
}) => {
  if (samples.length === 0) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-center text-xs text-slate-400">
        {title}: 실행 후 실시간 WebGPU 버퍼 점유 타임라인이 여기에 표시됩니다.
      </div>
    );
  }

  const W = 640;
  const H = height;
  const padL = 46;
  const padR = 16;
  const padT = 18;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const minT = samples[0].tMs;
  const maxT = Math.max(minT + 1, samples[samples.length - 1].tMs);
  const spanT = maxT - minT;
  const rawMaxMB = Math.max(
    8,
    ...samples.map((s) => Math.max(s.activeGpuMB, s.peakGpuMB)),
  );
  const maxMB = Math.ceil(rawMaxMB * 1.15);

  const xOf = (t: number) => padL + ((t - minT) / spanT) * plotW;
  const yOf = (mb: number) => padT + plotH - (mb / maxMB) * plotH;

  const points = samples.map((s) => `${xOf(s.tMs).toFixed(1)},${yOf(s.activeGpuMB).toFixed(1)}`).join(' ');
  const areaPoints = `${xOf(samples[0].tMs).toFixed(1)},${(padT + plotH).toFixed(1)} ${points} ${xOf(samples[samples.length - 1].tMs).toFixed(1)},${(padT + plotH).toFixed(1)}`;

  const peakMB = Math.max(...samples.map((s) => Math.max(s.activeGpuMB, s.peakGpuMB)), 0);
  const endMB = samples[samples.length - 1].activeGpuMB;
  const postReleaseSamples = samples.filter((s) => s.event === 'after-release' && s.unreleasedGpuMB > 0.5);

  return (
    <div className="rounded-xl border border-slate-800/90 bg-slate-950/75 p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-medium text-slate-200">{title}</span>
        <div className="flex items-center gap-3 mono-num text-[11px]">
          <span className="text-cyan-300">Peak: {peakMB.toFixed(1)} MB</span>
          <span className={endMB > 1 ? 'text-rose-400 font-semibold' : 'text-emerald-400 font-semibold'}>
            End Residual: {endMB.toFixed(1)} MB
          </span>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto overflow-visible select-none">
        <defs>
          <linearGradient id={`grad-${accentColor.replace('#', '')}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={accentColor} stopOpacity="0.38" />
            <stop offset="100%" stopColor={accentColor} stopOpacity="0.02" />
          </linearGradient>
        </defs>

        {/* Horizontal gridlines */}
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const val = maxMB * frac;
          const y = yOf(val);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="rgba(148,163,184,0.14)" strokeWidth="1" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9.5" fill="#94a3b8" className="mono-num">
                {val.toFixed(0)}
              </text>
            </g>
          );
        })}

        {/* Peak dashed line */}
        <line
          x1={padL}
          y1={yOf(peakMB)}
          x2={W - padR}
          y2={yOf(peakMB)}
          stroke="#f59e0b"
          strokeDasharray="4 4"
          strokeWidth="1"
          opacity="0.7"
        />

        {/* Active VRAM area & polyline */}
        <polygon points={areaPoints} fill={`url(#grad-${accentColor.replace('#', '')})`} />
        <polyline
          fill="none"
          stroke={accentColor}
          strokeWidth="2.2"
          strokeLinejoin="round"
          points={points}
        />

        {/* Post-release leaked/residual markers */}
        {postReleaseSamples.map((s, idx) => (
          <circle
            key={`${s.stageId}-${idx}`}
            cx={xOf(s.tMs)}
            cy={yOf(s.activeGpuMB)}
            r="3.5"
            fill="#fb7185"
            stroke="#0f172a"
            strokeWidth="1.2"
          />
        ))}

        {/* X axis ticks */}
        {[0, 0.5, 1].map((frac) => {
          const t = minT + spanT * frac;
          return (
            <text
              key={frac}
              x={xOf(t)}
              y={H - 6}
              textAnchor={frac === 0 ? 'start' : frac === 1 ? 'end' : 'middle'}
              fontSize="9.5"
              fill="#94a3b8"
              className="mono-num"
            >
              {((t - minT) / 1000).toFixed(2)}s
            </text>
          );
        })}
        <text x={8} y={padT + 8} fontSize="9" fill="#64748b">
          MB
        </text>
      </svg>

      {postReleaseSamples.length > 0 && (
        <p className="mt-1.5 text-[11px] text-rose-300/90">
          ● 붉은 점: `session.release()` 호출 이후에도 해제되지 않고 잔류한 WebGPU 버퍼 (`#34237` 패턴)
        </p>
      )}
    </div>
  );
};
