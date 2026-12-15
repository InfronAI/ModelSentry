import { useEffect, useState } from 'react';
import { ArrowRightLeft } from 'lucide-react';
import { api } from '../api';
import { SeverityBadge, scoreColor } from '../components/SeverityBadge';
import { countLabel, formatNumber, label, stageLabel } from '../service';
import type { CompareResult, RunSummary } from '../types';
import { useRunPage } from '../useRunPage';

const signed = (n: number | null) => (n == null ? 'N/A' : (n > 0 ? '+' : '') + n);
const statusLabels: Record<string, string> = {
  new: 'New in matched scope',
  newly_observed_scope: 'Observed in B only · different scope',
  different_samples: 'Observed in different samples',
  persisting: 'Observed in both',
  not_reproduced: 'Not reproduced in B',
  untested: 'Not tested in B',
  insufficient: 'Insufficient evidence',
  reviewed_inactive: 'Closed by review in B',
};

function RunPicker({
  title,
  selected,
  choose,
  runs,
  searchable,
}: {
  title: string;
  selected: RunSummary;
  choose: (r: RunSummary) => void;
  runs: RunSummary[];
  searchable: boolean;
}) {
  const [term, setTerm] = useState('');
  const active = searchable && !!term.trim();
  const { page, error, loading } = useRunPage({ query: term, enabled: active });
  const choices = active ? page?.runs || [] : runs;
  const options = choices.some((r) => r.run_id === selected.run_id) ? choices : [selected, ...choices];
  return (
    <div className="caption min-w-0">
      <span>{title}</span>
      {searchable && (
        <input
          type="search"
          maxLength={256}
          className="field"
          aria-label={'Find ' + title}
          placeholder="Search all runs by name or ID"
          value={term}
          onChange={(e) => setTerm(e.target.value)}
        />
      )}
      {active && (
        <span className="secondary" aria-live="polite">
          {error ||
            (loading
              ? 'Searching…'
              : page && page.total > choices.length
                ? 'Showing first ' + choices.length + ' of ' + page.total
                : countLabel(page?.total ?? 0, 'match', 'matches'))}
        </span>
      )}
      <select
        aria-label={title}
        className="field"
        value={selected.run_id}
        onChange={(e) => {
          const choice = options.find((r) => r.run_id === e.target.value);
          if (choice) choose(choice);
        }}
      >
        {options.map((r) => (
          <option key={r.run_id} value={r.run_id}>
            {r.target_name} · {r.profile} · {r.run_id} · {r.status}
          </option>
        ))}
      </select>
    </div>
  );
}

export function ComparePage() {
  const { page, loading, error: loadError, refresh } = useRunPage();
  const runs = page?.runs || [];
  const [left, setLeft] = useState<RunSummary>();
  const [right, setRight] = useState<RunSummary>();
  const [result, setResult] = useState<CompareResult>();
  const [error, setError] = useState('');
  const reference = left || runs[1];
  const comparison = right || runs[0];
  const a = reference?.run_id || '';
  const b = comparison?.run_id || '';
  const searchable = !!page && page.total > runs.length;
  useEffect(() => {
    setResult(undefined);
    setError('');
    if (!a || !b || a === b) return;
    const controller = new AbortController();
    api
      .compareRuns(a, b, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setResult(data);
      })
      .catch((err) => {
        if (!controller.signal.aborted) setError(err.message);
      });
    return () => controller.abort();
  }, [a, b]);
  const bar = (v: number | null, baseline: boolean) => (
    <div className="flex items-center gap-3">
      <span className="text-xs text-slate-400">{baseline ? 'A' : 'B'}</span>
      <div className="relative bg-slate-800 h-2 flex-1 rounded-full">
        {v != null && (
          <div
            style={{ width: v + '%' }}
            className={'rounded-full h-full ' + (baseline ? 'bg-indigo-400' : 'bg-cyan-400')}
          />
        )}
      </div>
      <span className="text-right w-12 text-sm">{formatNumber(v)}</span>
    </div>
  );
  return (
    <section className="space-y-5">
      <h1 className="heading">Compare scan results</h1>
      {loadError ? (
        <div className="notice" role="alert">
          {loadError}{' '}
          <button className="underline" onClick={refresh}>
            Retry
          </button>
        </div>
      ) : loading ? (
        <p className="secondary" role="status">
          Loading saved scans…
        </p>
      ) : runs.length < 2 ? (
        <p className="panel secondary">Two saved scans are needed to compare observations.</p>
      ) : (
        <>
          <div className="panel grid gap-4 sm:grid-cols-[1fr_auto_1fr] sm:items-end">
            <RunPicker
              title="A · Reference run"
              selected={reference}
              choose={setLeft}
              runs={runs}
              searchable={searchable}
            />
            <button
              className="btn py-3"
              onClick={() => {
                setLeft(comparison);
                setRight(reference);
              }}
              aria-label="Swap runs"
            >
              <ArrowRightLeft size={16} />
            </button>
            <RunPicker
              title="B · Comparison run"
              selected={comparison}
              choose={setRight}
              runs={runs}
              searchable={searchable}
            />
          </div>
          {a === b && <p className="notice">Select two different runs.</p>}
          {error && (
            <p role="alert" className="notice">
              {error}
            </p>
          )}
          {a !== b && !error && !result && (
            <p className="secondary" role="status">
              Comparing measurements…
            </p>
          )}
        </>
      )}
      {result && (
        <>
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {[result.run_a, result.run_b].map((r, i) => (
              <section className="panel" key={r.run_id}>
                <h2 className="font-semibold">
                  {i ? 'B' : 'A'} ·{' '}
                  <a href={'#run/' + r.run_id} className="hover:text-cyan-300 underline-offset-4 underline">
                    {r.target_name}
                  </a>
                </h2>
                <div className="flex gap-3 items-center mt-4 flex-wrap">
                  <strong className={'text-3xl ' + scoreColor(r.overall_score)}>
                    {formatNumber(r.overall_score)}
                  </strong>
                  <SeverityBadge value={r.risk_level} />
                </div>
                <p className="text-xs text-slate-400 mt-3">{r.name}</p>
              </section>
            ))}
            <section className="panel sm:col-span-2 lg:col-span-1">
              <h2 className="eyebrow">Score change · B minus A</h2>
              <div className="text-3xl font-bold mt-3">{signed(result.overall_score_delta)}</div>
              <p className="secondary mt-2">
                {result.comparable
                  ? 'Same measured scope and scoring version.'
                  : 'Incomparable totals. Review the coverage differences below.'}
              </p>
            </section>
          </div>
          {!result.comparable && (
            <div className="notice">
              Score changes are hidden for unmatched checks. Differences include{' '}
              {result.scope_differences.map((k) => stageLabel[k] || label(k)).join(' · ')}
            </div>
          )}
          <div className="panel">
            <h2 className="font-semibold mb-4">Domain results</h2>
            <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-6">
              {result.domain_deltas.map((d) => (
                <div className="space-y-1" key={d.domain}>
                  <div className="flex justify-between gap-2 items-baseline text-sm mb-2">
                    <strong>{stageLabel[d.domain]}</strong>
                    <span className="text-slate-400">Δ {signed(d.delta)}</span>
                  </div>
                  {bar(d.score_a, true)}
                  {bar(d.score_b, false)}
                </div>
              ))}
            </div>
          </div>
          <section className="panel">
            <h2 className="font-semibold">Issue changes</h2>
            <p className="secondary mt-1 mb-3">A missing observation alone cannot establish a fix.</p>
            {result.issue_changes.map((change) => (
              <div
                key={change.fingerprint}
                className="grid md:grid-cols-[1.5fr_1fr_1fr] gap-1 md:gap-4 py-3 border-t border-slate-800 text-xs"
              >
                <strong className="font-mono text-slate-200">{change.rule_id}</strong>
                <span className="text-slate-400">{change.case_id || stageLabel[change.domain]}</span>
                <span className="text-cyan-200">{statusLabels[change.status] || label(change.status)}</span>
              </div>
            ))}
            {!result.issue_changes.length && (
              <p className="secondary">Neither run has active observations.</p>
            )}
          </section>
        </>
      )}
    </section>
  );
}
