import React from 'react';

const STYLE_MAP: Record<string, string> = {
  INCONCLUSIVE: 'bg-amber-500/10 text-amber-200 border-amber-500/40',
  failed: 'bg-rose-500/10 text-rose-200 border-rose-500/40',
  partial: 'bg-amber-500/10 text-amber-200 border-amber-500/40',
  running: 'bg-cyan-500/10 text-cyan-200 border-cyan-500/40',
  CRITICAL: 'bg-red-500/15 text-red-300 border-red-500/40',
  HIGH: 'bg-orange-500/15 text-orange-300 border-orange-500/40',
  MEDIUM: 'bg-amber-500/15 text-amber-200 border-amber-500/40',
  LOW: 'bg-sky-500/15 text-sky-300 border-sky-500/40',
  INFO: 'bg-slate-500/15 text-slate-300 border-slate-500/40',
  SAFE: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
  open: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/40',
  confirmed: 'bg-red-500/15 text-red-300 border-red-500/40',
  false_positive: 'bg-slate-600/20 text-slate-400 border-slate-600/40 line-through',
  accepted_risk: 'bg-amber-500/15 text-amber-200 border-amber-500/40',
  mitigated: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
};

export const SeverityBadge: React.FC<{ value: string; className?: string }> = ({ value, className = '' }) => {
  const cls = STYLE_MAP[value] || 'bg-slate-700/40 text-slate-200 border-slate-600';
  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold border tracking-wide ${cls} ${className}`}
    >
      {value === 'SAFE' ? 'No active risk in scope' : value.replace(/_/g, ' ')}
    </span>
  );
};

export function scoreColor(score: number | null): string {
  if (score === null) return 'text-slate-400';
  if (score >= 85) return 'text-emerald-400';
  if (score >= 65) return 'text-amber-400';
  if (score >= 45) return 'text-orange-400';
  return 'text-red-400';
}
