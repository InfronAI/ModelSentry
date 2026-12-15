import { useState, useEffect } from 'react';
import { Activity, AlertTriangle, Download, Hourglass, Plus, RefreshCw, Trash2 } from 'lucide-react';
import { api } from '../api';
import { SeverityBadge, scoreColor } from '../components/SeverityBadge';
import { formatNumber, useService } from '../service';
import { useRunPage } from '../useRunPage';
import type { RunSummary } from '../types';

interface Props {
  onSelectRun: (id: string) => void;
  onNavigateNew: () => void;
}

export function DashboardPage({ onSelectRun, onNavigateNew }: Props) {
  const { canScan, canDelete } = useService();
  const [error, setError] = useState('');
  const [filter, setFilter] = useState('');
  const [status, setStatus] = useState('all');
  const limit = 25;
  const [offset, setOffset] = useState(0);
  const {
    page,
    summary,
    error: loadError,
    loading,
    refresh: onRefresh,
  } = useRunPage({ limit, offset, query: filter, status, live: true });
  const rows = page?.runs || [];
  useEffect(() => {
    if (page && offset > 0 && page.total <= offset)
      setOffset(Math.max(0, Math.ceil(page.total / limit) - 1) * limit);
  }, [offset, page]);
  const turn = (start: number) => {
    setOffset(Math.max(start, 0));
    document.getElementById('scan-history')?.scrollIntoView({ block: 'start' });
  };
  const cards = [
    {
      title: 'Saved scans',
      count: summary?.total,
      hint: summary ? summary.running + ' running' : 'All saved runs',
      icon: Activity,
      color: 'text-cyan-300',
    },
    {
      title: 'Incomplete evidence',
      count: summary?.incomplete,
      hint: 'Includes legacy runs',
      icon: Hourglass,
      color: 'text-amber-300',
    },
    {
      title: 'Critical issues',
      count: summary?.critical,
      hint: 'Active across runs',
      icon: AlertTriangle,
      color: 'text-rose-300',
    },
    {
      title: 'High issues',
      count: summary?.high,
      hint: 'Active across runs',
      icon: AlertTriangle,
      color: 'text-orange-300',
    },
  ];
  const act = async (run: RunSummary, remove = false) => {
    if (
      remove &&
      !window.confirm(
        'Delete the record for ' +
          run.target_name +
          ' · r' +
          run.revision +
          '? Disk reports, checkpoints and audit history will remain.',
      )
    )
      return;
    setError('');
    try {
      if (remove) {
        await api.deleteRun(run.run_id, run.revision);
        onRefresh();
      } else await api.download(run.run_id, 'html', 'active', run.revision);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap justify-between gap-4 items-center">
        <div>
          <h1 className="heading">Security audit dashboard</h1>
          <p className="secondary mt-1">
            Check execution status and evidence before comparing model results.
          </p>
        </div>
        <div className="flex gap-2">
          <button className="btn" onClick={onRefresh} disabled={loading}>
            <RefreshCw size={15} className={loading ? 'animate-spin' : ''} />
            Refresh
          </button>
          {canScan && (
            <button className="primary" onClick={onNavigateNew}>
              <Plus size={17} />
              New model scan
            </button>
          )}
        </div>
      </div>
      {(error || loadError) && (
        <p role="alert" className="notice">
          {error || loadError}
        </p>
      )}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4">
        {cards.map(({ title, count, hint, icon: Icon, color }) => (
          <div className="panel flex flex-col" key={title}>
            <div className="flex justify-between items-start gap-1 flex-1">
              <h2 className="eyebrow">{title}</h2>
              <Icon size={17} className={'shrink-0 ' + color} />
            </div>
            <strong className={'block mt-4 text-3xl tracking-tight ' + (count ? color : 'text-slate-200')}>
              {count ?? '—'}
            </strong>
            <div className="text-xs text-slate-400 mt-1">{hint}</div>
          </div>
        ))}
      </div>
      <section id="scan-history" className="panel !p-0 scroll-mt-28" aria-busy={loading}>
        <div className="flex flex-wrap items-center justify-between gap-4 px-4 sm:px-5 py-4">
          <h2 className="font-bold">
            Scan history{' '}
            <span className="text-slate-400 font-normal text-sm ml-1">
              {page
                ? rows.length
                  ? offset + 1 + '–' + (offset + rows.length) + ' of ' + page.total
                  : '0 results'
                : ''}
            </span>
          </h2>
          <div className="flex flex-wrap sm:flex-nowrap gap-2 w-full sm:w-auto">
            <input
              className="field flex-1 min-w-36"
              type="search"
              placeholder="Find a model or run"
              value={filter}
              maxLength={256}
              onChange={(e) => {
                setOffset(0);
                setFilter(e.target.value);
              }}
              aria-label="Search scans"
            />
            <select
              className="field !w-auto"
              aria-label="Filter status"
              value={status}
              onChange={(e) => {
                setOffset(0);
                setStatus(e.target.value);
              }}
            >
              <option value="all">All statuses</option>
              {['pending', 'running', 'completed', 'partial', 'failed', 'cancelled'].map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
          </div>
        </div>
        {!loadError && !rows.length && (
          <p className="p-8 text-center secondary">
            {!page || loading
              ? 'Loading scans…'
              : summary?.total
                ? 'No matching scans.'
                : 'No saved scans yet.'}
          </p>
        )}
        <div className="hidden lg:grid grid-cols-[2.6fr_1fr_1fr_1.65fr_1.1fr_6rem] text-xs tracking-wide uppercase text-slate-400 gap-4 bg-slate-950/50 px-5 py-3">
          <span>Target and scan</span>
          <span>Profile</span>
          <span>Score</span>
          <span>Risk in scope</span>
          <span>Status</span>
          <span>Actions</span>
        </div>
        {rows.map((r) => (
          <article
            key={r.run_id}
            className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-[2.6fr_1fr_1fr_1.65fr_1.1fr_6rem] gap-3 lg:gap-4 items-center border-t border-slate-800 p-4 sm:px-5 text-sm hover:bg-slate-800/30"
          >
            <button
              className="col-span-full lg:col-span-1 text-left min-w-0 group"
              onClick={() => onSelectRun(r.run_id)}
            >
              <span className="block text-white font-semibold group-hover:text-cyan-300">
                {r.target_name}
              </span>
              <span className="text-xs text-slate-400">
                {r.name} · {new Date(r.created_at).toLocaleString()}
              </span>
            </button>
            <span className="font-mono text-xs text-cyan-200">{r.profile}</span>
            <span className={'font-bold ' + scoreColor(r.overall_score)}>
              {formatNumber(r.overall_score)}
              {r.overall_score != null && <small className="text-slate-400 font-normal"> / 100</small>}
            </span>
            <div className="min-w-0">
              <SeverityBadge value={r.risk_level} />
            </div>
            <span
              className={
                r.status === 'completed'
                  ? 'text-emerald-300'
                  : r.status === 'running'
                    ? 'text-cyan-200'
                    : 'text-amber-200'
              }
            >
              {r.status}
            </span>
            <div className="flex gap-2 items-center col-span-2 sm:col-span-1">
              <button
                aria-label={'Download report for ' + r.target_name}
                title="Download active HTML report"
                className="btn !p-2"
                disabled={['running', 'pending'].includes(r.status)}
                onClick={() => act(r)}
              >
                <Download size={15} />
              </button>
              {canDelete && (
                <button
                  aria-label={'Delete ' + r.target_name}
                  title="Delete database record"
                  className="btn !p-2 hover:text-rose-300"
                  disabled={['running', 'pending'].includes(r.status)}
                  onClick={() => act(r, true)}
                >
                  <Trash2 size={15} />
                </button>
              )}
            </div>
          </article>
        ))}
        {page && page.total > limit && (
          <div className="flex items-center justify-between gap-2 border-t border-slate-800 px-4 py-3">
            <button className="btn" disabled={loading || offset === 0} onClick={() => turn(offset - limit)}>
              Previous
            </button>
            <span className="secondary" aria-live="polite">
              Page {Math.floor(offset / limit) + 1} of {Math.ceil(page.total / limit)}
            </span>
            <button
              className="btn"
              disabled={loading || offset + rows.length >= page.total}
              onClick={() => turn(offset + limit)}
            >
              Next
            </button>
          </div>
        )}
      </section>
    </section>
  );
}
