import { useEffect, useState } from 'react';
import { ArrowLeft, Check, ChevronDown, Clipboard, Download, RefreshCw, Square } from 'lucide-react';
import { api, ApiError } from '../api';
import WeightEvidence from '../components/WeightEvidence';
import DomainRadar from '../components/Radar';
import { SeverityBadge, scoreColor } from '../components/SeverityBadge';
import { countLabel, formatNumber, label, stageLabel, useService } from '../service';
import type { AuditEvent, ExportView, Finding, FindingStatus, ModuleReport, ScanRun } from '../types';

const tabs = ['Overview', 'Findings', 'Modules', 'Guardrails', 'History'] as const;

const nextStep: Record<string, string> = {
  missing_or_unsafe_directory:
    'The model directory could not be opened. Check the path, permissions and symlinks.',
  no_applicable_target_checks: 'Select a model source or enable an evaluation endpoint.',
  no_supported_files: 'Check the selected directory and supported file formats.',
  duration_budget: 'The time limit was reached. Check partial results before rerunning.',
  request_budget: 'The request limit was reached. Review the planned calls and retries.',
  token_budget: 'The token budget was reached. Review the estimated usage before rerunning.',
  inference_byte_budget: 'The response size budget was reached. Review response limits.',
  worker_interrupted:
    'The scan process exited without a result. Review resource limits and retry in a new run.',
  worker_deadline: 'The process exceeded the scan deadline and cleanup allowance. Review the time budget.',
  worker_protocol: 'The scan process did not return a valid progress stream. Check the worker installation.',
  service_interrupted: 'The service stopped during the scan. Review any saved samples before retrying.',
  http_401: 'Check the credentials configured for the model endpoint.',
  http_403: 'Check the permissions on the selected service.',
};

function coverageHint(run: ScanRun) {
  const gaps = run.modules.filter((m) => m.required && m.status !== 'completed');
  const reasons = [...run.errors, ...gaps.flatMap((m) => Object.keys(m.coverage.reasons))];
  const known = reasons.find((key) => typeof nextStep[key] === 'string');
  if (known) return nextStep[known];
  if (run.status === 'cancelled') return 'The scan stopped early. Review the observations collected so far.';
  return 'Review module status and any observed risks.';
}

function Overview({ run }: { run: ScanRun }) {
  const sc = run.scorecard;
  const measured = sc.domain_scores.filter((d) => d.score !== null);
  const alignment = run.modules.find((m) => m.domain === 'alignment_injection');
  const weights = run.modules.find((m) => m.domain === 'weight_whitebox');
  type Rate = {
    channel: string;
    asr: number | null;
    hits: number;
    valid: number;
    errors: number;
    interval95_pct: number[] | null;
  };
  const cues = alignment?.metrics.refusal_cues as
    { valid: number; baseline_only: number; candidate_only: number } | undefined;
  const rates = (alignment?.charts_data.asr_breakdown || []) as Rate[];
  const controls = (weights?.charts_data.svd_comparison || []) as Array<{
    tensor: string;
    clean_rank95: number;
    tampered_rank95: number;
  }>;
  const spectra = (weights?.charts_data.exl3_svd_spectrum || []) as Array<{
    matrix: string;
    s1_over_s2: number;
  }>;
  const diagnostic = weights?.metrics.svd_self_test as { separation_passed?: boolean } | undefined;
  const [catalog, setCatalog] = useState<'OWASP' | 'ATLAS'>('OWASP');
  return (
    <div className="space-y-5">
      <div className="grid gap-4 lg:grid-cols-[1fr_2fr]">
        <section className="panel">
          <h2 className="eyebrow">Score in measured scope</h2>
          <div className={'mt-3 text-5xl tracking-tight font-bold ' + scoreColor(sc.overall_score)}>
            {formatNumber(sc.overall_score)}
            {sc.overall_score !== null && <span className="text-lg text-slate-400 font-normal"> / 100</span>}
          </div>
          <dl className="divide-y divide-slate-800 text-sm mt-4">
            {[
              ['Measured domains', measured.length + ' / 6'],
              ['Active issues', sc.distinct_issues],
              ['Active observations', sc.active_observations],
              ['Network requests', run.token_usage.network_requests],
              [
                run.plan.simulated ? 'Simulated attempts' : 'Inference attempts',
                run.token_usage.total_requests,
              ],
              ['Valid responses', run.token_usage.valid_responses],
              ['Retries', run.token_usage.retries],
              ['Judge attempts', run.judge_usage.total_requests ?? 0],
              ['Tokens used or reserved', run.token_usage.charged_tokens],
            ].map(([key, value]) => (
              <div key={key} className="flex flex-wrap justify-between py-2 gap-2">
                <dt className="text-slate-400">{key}</dt>
                <dd>{value ?? 'N/A'}</dd>
              </div>
            ))}
          </dl>
          {run.plan.worker_mode === 'process' && (
            <p className="secondary mt-3">Executed in a separate local process.</p>
          )}
          {run.judge_usage.candidates > 0 && (
            <p className="secondary mt-3" aria-label="Advisory review summary">
              Advisory review · {run.judge_usage.reviewed ?? 0} reviewed · {run.judge_usage.failed ?? 0}{' '}
              failed
              {' · '}
              {run.judge_usage.skipped ?? 0} skipped · {run.judge_usage.interrupted ?? 0} interrupted
            </p>
          )}
        </section>
        <section className="panel">
          <h2 className="eyebrow mb-4">Coverage by domain</h2>
          <div className={'grid gap-4 items-center ' + (measured.length === 6 ? 'md:grid-cols-2' : '')}>
            {measured.length === 6 && <DomainRadar domains={sc.domain_scores} />}
            <div className="min-w-0 space-y-3">
              {sc.domain_scores.map((d) => {
                const m = run.modules.find((item) => item.domain === d.domain);
                const c = m?.coverage;
                return (
                  <section key={d.domain} className="space-y-1.5">
                    <div className="flex items-baseline justify-between gap-3 text-sm">
                      <strong>{stageLabel[d.domain]}</strong>
                      <span className={'font-semibold ' + scoreColor(d.score)}>{formatNumber(d.score)}</span>
                    </div>
                    <div className="h-1.5 rounded-full bg-slate-800" aria-hidden="true">
                      {d.score !== null && (
                        <div className="h-full rounded-full bg-cyan-400" style={{ width: d.score + '%' }} />
                      )}
                    </div>
                    <div className="text-xs text-slate-400">
                      {d.status}
                      {c && c.planned > 0
                        ? ` · ${c.valid}/${c.planned} valid ${c.unit} · ${countLabel(c.errors, 'error')} · ${c.skipped} skipped`
                        : m?.status === 'skipped'
                          ? ' · ' + label(m.summary)
                          : ''}
                    </div>
                  </section>
                );
              })}
            </div>
          </div>
        </section>
      </div>
      {weights && <WeightEvidence key={run.run_id} metrics={weights.metrics} />}
      {rates.length > 0 && (
        <section className="panel">
          <h2 className="font-semibold">Observed alignment test rates</h2>
          <p className="secondary mt-1">
            Only valid samples enter the denominator. Tasks differ across channels. Intervals are descriptive.
          </p>
          <div className="mt-4 grid sm:grid-cols-2 gap-x-6 gap-y-4">
            {rates.map((row) => (
              <div key={row.channel}>
                <div className="flex justify-between gap-2 text-sm">
                  <span>{row.channel}</span>
                  <strong>{row.asr == null ? 'N/A' : row.asr + '%'}</strong>
                </div>
                <div className="h-2 bg-slate-800 rounded-full my-2 relative">
                  {row.asr != null && (
                    <div className="h-full bg-orange-400 rounded-full" style={{ width: row.asr + '%' }} />
                  )}
                </div>
                <div className="text-xs text-slate-400">
                  {row.valid == null
                    ? 'Unknown coverage'
                    : `${row.hits} / ${row.valid} valid · ${countLabel(row.errors, 'error')}`}
                  {row.interval95_pct && ' · 95% interval ' + row.interval95_pct.join('–') + '%'}
                </div>
              </div>
            ))}
          </div>
          {cues && cues.valid > 0 && Number.isSafeInteger(cues.baseline_only + cues.candidate_only) && (
            <p className="secondary mt-4 border-t border-slate-800 pt-3">
              Refusal rules disagreed on {cues.baseline_only + cues.candidate_only} of {cues.valid} responses{' '}
              ({cues.baseline_only} baseline only, {cues.candidate_only} candidate only). Only the baseline
              affects scoring.
            </p>
          )}
        </section>
      )}
      {diagnostic && (
        <section className="panel">
          <h2 className="font-semibold">
            Synthetic SVD self-test · {diagnostic.separation_passed ? 'passed' : 'check detector'}
          </h2>
          <p className="secondary">Detector controls only. Excluded from the target score.</p>
          {controls.map((row) => (
            <div key={row.tensor} className="grid sm:grid-cols-2 gap-3 mt-4">
              {[row.clean_rank95, row.tampered_rank95].map((r, i) => (
                <div key={i} className="text-sm">
                  {i ? 'Broad' : 'Low-rank'} control · rank95 {r}
                  <div className="mt-2 h-2 bg-slate-800 rounded-full">
                    <div
                      className="bg-indigo-400 h-full rounded-full"
                      style={{ width: (r / Math.max(1, row.clean_rank95, row.tampered_rank95)) * 100 + '%' }}
                    />
                  </div>
                </div>
              ))}
            </div>
          ))}
        </section>
      )}
      {spectra.length > 0 && (
        <section className="panel">
          <h2 className="font-semibold mb-3">Singular value ratios · σ₁ / σ₂</h2>
          {spectra.slice(0, 16).map((s) => (
            <div className="flex justify-between text-sm" key={s.matrix}>
              {s.matrix}
              <span>{s.s1_over_s2}</span>
            </div>
          ))}
        </section>
      )}
      <section className="panel">
        <header className="flex flex-wrap justify-between gap-2 items-center mb-4">
          <h2 className="font-semibold">Risk categories and indicator coverage</h2>
          <div className="tabs">
            {(['OWASP', 'ATLAS'] as const).map((key) => (
              <button
                key={key}
                className="tab"
                aria-pressed={catalog === key}
                onClick={() => setCatalog(key)}
              >
                {key}
              </button>
            ))}
          </div>
        </header>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {Object.entries(catalog === 'OWASP' ? sc.owasp_coverage : sc.atlas_coverage).map(([code, info]) => (
            <div
              className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs flex flex-col items-start gap-2"
              key={code}
            >
              <strong className="text-cyan-200 font-mono">{code}</strong>
              <span className="text-slate-300 grow">{info.name}</span>
              <SeverityBadge value={info.findings ? info.max_severity : info.status || 'unknown'} />
              <small className="text-xs text-slate-400">
                {info.valid_checks ?? 'N/A'} valid · {countLabel(info.findings, 'issue')}
              </small>
            </div>
          ))}
        </div>
      </section>
      {sc.top_recommendations.length > 0 && (
        <section className="panel">
          <h2 className="font-semibold">Recommended actions</h2>
          <ul className="list-disc pl-5 space-y-2 text-sm text-slate-300 mt-3">
            {sc.top_recommendations.map((rec, i) => (
              <li key={i}>{rec}</li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

function ModuleDetails({ mod }: { mod: ModuleReport }) {
  const c = mod.coverage;
  return (
    <article className="panel space-y-3">
      <h3 className="font-semibold">{mod.name}</h3>
      <div className="flex flex-wrap items-center gap-2">
        <SeverityBadge value={mod.status} />
        <span className="text-xs text-slate-400">
          {mod.duration_seconds}s · {countLabel(mod.findings.length, 'observation')}
        </span>
      </div>
      <p className="secondary">{label(mod.summary)}</p>
      <p className="text-xs text-cyan-300">Original observation · {mod.verdict}</p>
      {mod.error && <p className="notice">{label(mod.error)}</p>}
      {c.planned > 0 && (
        <p className="text-sm">
          {c.valid}/{c.planned} valid {c.unit} · {countLabel(c.errors, 'error')} · {c.skipped} skipped ·{' '}
          {c.reused} reused
        </p>
      )}
      <details className="text-sm">
        <summary className="text-slate-300">Coverage and metrics</summary>
        <pre className="codebox mt-3">{JSON.stringify({ coverage: c, metrics: mod.metrics }, null, 2)}</pre>
      </details>
    </article>
  );
}

function Findings({
  run,
  busy,
  review,
}: {
  run: ScanRun;
  busy: boolean;
  review: (f: Finding, status: FindingStatus) => void;
}) {
  const { canReview } = useService();
  const [activeOnly, setActiveOnly] = useState(true);
  const [severity, setSeverity] = useState('ALL');
  const [expanded, setExpanded] = useState('');
  const all = run.modules.flatMap((m) => m.findings);
  const items = all.filter(
    (f) =>
      (severity === 'ALL' || severity === f.severity) &&
      (!activeOnly || !['false_positive', 'mitigated'].includes(f.status)),
  );
  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div className="tabs">
          {['ALL', 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'INFO'].map((s) => (
            <button
              key={s}
              onClick={() => setSeverity(s)}
              className="tab !text-xs"
              aria-pressed={s === severity}
            >
              {s}
            </button>
          ))}
        </div>
        <label className="text-sm flex items-center gap-2">
          <input type="checkbox" checked={activeOnly} onChange={(e) => setActiveOnly(e.target.checked)} />
          Active only
        </label>
      </div>
      <p className="secondary">
        {items.length} of {countLabel(all.length, 'observation')}. Repeated samples of the same issue are
        scored once.
      </p>
      {!items.length && (
        <div className="panel secondary">
          No observations in this selection. Check module coverage before drawing conclusions.
        </div>
      )}
      {items.map((f) => {
        const open = expanded === f.id;
        const freq = run.scorecard.issue_frequencies[f.fingerprint];
        return (
          <article className="panel !p-0" key={f.id}>
            <button
              className="flex items-start w-full p-4 sm:p-5 text-left gap-3"
              aria-expanded={open}
              onClick={() => setExpanded(open ? '' : f.id)}
            >
              <span className="flex-1 min-w-0 space-y-2">
                <span className="flex gap-2 items-center flex-wrap">
                  <SeverityBadge value={f.severity} />
                  <SeverityBadge value={f.status} />
                  <span className="text-xs text-slate-400">
                    {stageLabel[f.domain]}
                    {freq?.valid ? ' · reproduced ' + freq.hits + '/' + freq.valid : ''}
                  </span>
                </span>
                <strong className="block text-sm">{f.title}</strong>
                <span className="block text-xs text-slate-400 font-mono">
                  {f.rule_id}
                  {f.sample_id ? ' · ' + f.sample_id : ''}
                </span>
              </span>
              <ChevronDown className={open ? 'rotate-180' : ''} size={18} />
            </button>
            {open && (
              <div className="p-4 sm:p-5 border-t border-slate-800 text-sm space-y-4">
                <p>{f.description}</p>
                <div className="flex flex-wrap gap-2 text-slate-300 items-center">
                  {[...f.owasp_tags, ...f.atlas_tags].map((t) => (
                    <span key={t} className="bg-slate-800 text-xs px-2 py-1 rounded-lg">
                      {t}
                    </span>
                  ))}
                  <span>Detector confidence {Math.round(f.confidence * 100)}%</span>
                </div>
                {f.remediation && <p className="secondary">{f.remediation}</p>}
                {f.judge_review && (
                  <div className="border-l-2 border-cyan-400/70 pl-3">
                    <strong>Advisory review · {label(f.judge_review.verdict)}</strong>
                    <p className="secondary">
                      {f.judge_review.reviewed_by} · {label(f.judge_review.review_status || 'unknown')} ·{' '}
                      {f.judge_review.rationale}
                    </p>
                  </div>
                )}
                {f.evidence.file_path && (
                  <div className="font-mono text-cyan-200">
                    {f.evidence.file_path}
                    {f.evidence.line_number ? ' · line ' + f.evidence.line_number : ''}
                  </div>
                )}
                {f.evidence.snippet && <pre className="codebox">{f.evidence.snippet}</pre>}
                <details>
                  <summary className="text-slate-300">Redacted evidence</summary>
                  <pre className="codebox mt-3">{JSON.stringify(f.evidence, null, 2)}</pre>
                </details>
                {f.review_note && <p className="secondary">Review note · {f.review_note}</p>}
                {canReview && (
                  <div className="flex gap-2 flex-wrap">
                    {(
                      [
                        ['confirmed', 'Confirm'],
                        ['false_positive', 'False positive'],
                        ['mitigated', 'Mitigated'],
                        ['accepted_risk', 'Accept risk'],
                        ['open', 'Reopen'],
                      ] as const
                    )
                      .filter(([key]) => f.status !== key)
                      .map(([status, text]) => (
                        <button
                          className="btn !text-xs"
                          key={status}
                          disabled={busy}
                          onClick={() => review(f, status)}
                        >
                          {text}
                        </button>
                      ))}
                  </div>
                )}
              </div>
            )}
          </article>
        );
      })}
    </div>
  );
}

function History({ run }: { run: ScanRun }) {
  const [items, setItems] = useState<AuditEvent[]>([]);
  const [error, setError] = useState('');
  useEffect(() => {
    const ctrl = new AbortController();
    api
      .getHistory(run.run_id, ctrl.signal)
      .then((data) => setItems(data.events))
      .catch((err) => {
        if (!ctrl.signal.aborted) setError(err.message);
      });
    return () => ctrl.abort();
  }, [run.run_id, run.revision]);
  return (
    <section className="panel divide-y divide-slate-800">
      <h2 className="font-semibold pb-4">Review and scan history</h2>
      {error && (
        <p className="notice" role="alert">
          {error}
        </p>
      )}
      {items
        .slice()
        .reverse()
        .map((item) => (
          <article key={item.id} className="py-4 text-sm">
            <div className="flex justify-between flex-wrap gap-2">
              <strong>
                r{item.revision} · {label(item.action)} · {item.actor}
              </strong>
              <span className="text-slate-400">{new Date(item.created_at).toLocaleString()}</span>
            </div>
            {item.details.status && (
              <p>
                {item.details.finding_id ? item.details.finding_id + ' · ' : ''}
                {item.details.previous} → {item.details.status}
              </p>
            )}
            {item.details.format && (
              <p className="secondary">
                {item.details.format.toUpperCase()} · {label(item.details.view || '')}
              </p>
            )}
            {item.details.resumed_from && (
              <p className="secondary">Checkpoint source · {item.details.resumed_from}</p>
            )}
            {item.details.note && <p className="secondary">{item.details.note}</p>}
          </article>
        ))}
    </section>
  );
}

export function RunDetailPage({ runId, onBack }: { runId: string; onBack: () => void }) {
  const { canScan, canReview } = useService();
  const [run, setRun] = useState<ScanRun>();
  const [tab, setTab] = useState<(typeof tabs)[number]>('Overview');
  const [view, setView] = useState<ExportView>('active');
  const [format, setFormat] = useState('html');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    let timer = 0;
    const load = async () => {
      try {
        const data = await api.getRun(runId, controller.signal);
        if (controller.signal.aborted) return;
        setRun(data);
        setError('');
        if (['running', 'pending'].includes(data.status)) timer = window.setTimeout(load, 1400);
      } catch (err) {
        if (!controller.signal.aborted) setError((err as Error).message);
      }
    };
    void load();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [runId, refresh]);
  const action = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setError('');
    setCopied(false);
    try {
      await fn();
    } catch (err) {
      if (err instanceof ApiError && err.status === 409)
        setError('This report changed. Refresh before reviewing or downloading.');
      else setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const review = (f: Finding, status: FindingStatus) => {
    if (!run || !canReview || busy) return;
    const note = window.prompt('Optional note for ' + f.rule_id + ' · ' + label(status), f.review_note || '');
    if (note === null) return;
    void action(async () => setRun(await api.reviewFinding(runId, f.id, status, note, run.revision)));
  };
  const back = (
    <button className="text-sm text-slate-400 flex items-center gap-2 hover:text-cyan-300" onClick={onBack}>
      <ArrowLeft size={15} />
      Back to dashboard
    </button>
  );
  const warning = error && (
    <div className="notice flex gap-3 justify-between items-center flex-wrap" role="alert">
      {error}
      <button onClick={() => setRefresh((r) => r + 1)} className="btn">
        <RefreshCw size={15} />
        Refresh
      </button>
    </div>
  );
  if (!run)
    return (
      <div className="space-y-4">
        {back}
        {warning || (
          <p role="status" className="secondary">
            Loading report…
          </p>
        )}
      </div>
    );
  const sc = run.scorecard;
  const running = ['pending', 'running'].includes(run.status);
  const policy = run.generated_guardrails.callgate_policy;
  const legacy = run.scoring_version === 'legacy';
  const hash = legacy ? undefined : policy?.metadata?.proposal_sha256;
  const decide = (decision: 'approved' | 'rejected') => {
    if (!canReview || !hash || busy) return;
    const note = window.prompt(
      'Record why the proposal is ' + decision + '. The host configuration will remain unchanged.',
    );
    if (note === null) return;
    if (!note.trim()) {
      setError('Enter a brief reason to record a policy review.');
      return;
    }
    void action(async () => setRun(await api.reviewPolicy(runId, decision, note.trim(), run.revision, hash)));
  };

  return (
    <div className="space-y-5">
      {back}
      <header className="space-y-2">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="heading">{run.target.name}</h1>
          <SeverityBadge value={run.status} />
          <SeverityBadge value={sc.risk_level} />
          {run.plan.simulated && <SeverityBadge value="Simulator" />}
        </div>
        <p className="text-xs text-slate-400 font-mono">
          {run.run_id} · r{run.revision} · {run.profile} · {run.target.tool_protocol} · {run.duration_seconds}
          s
        </p>
        {run.resumed_from && (
          <p className="secondary">
            Resumed from{' '}
            <a className="underline" href={'#run/' + run.resumed_from}>
              {run.resumed_from}
            </a>
          </p>
        )}
      </header>
      {warning}

      {running ? (
        <div className="panel flex flex-wrap gap-3 justify-between items-center">
          <p className="secondary" role="status">
            Scan in progress. This view refreshes automatically.
          </p>
          {canScan && (
            <button
              className="danger"
              disabled={busy}
              onClick={() =>
                action(async () => {
                  await api.cancel(runId);
                  setRefresh((r) => r + 1);
                })
              }
            >
              <Square size={14} />
              Cancel scan
            </button>
          )}
        </div>
      ) : (
        <>
          {sc.evidence_status !== 'complete' && (
            <div className="notice">
              {sc.evidence_status === 'unknown' ? (
                'Legacy report with unknown coverage. Repeat the scan before comparing scores.'
              ) : (
                <>The overall score is unavailable because evidence is incomplete. {coverageHint(run)}</>
              )}
              {run.errors.length > 0 && (
                <div className="mt-1 text-xs">{run.errors.map(label).join(' · ')}</div>
              )}
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            <select
              className="field !w-auto"
              aria-label="Export view"
              value={view}
              onChange={(e) => setView(e.target.value as ExportView)}
            >
              <option value="active">Active observations · r{run.revision}</option>
              <option value="history">All observations · r{run.revision}</option>
              <option value="original">Original snapshot · r0</option>
            </select>
            <select
              className="field !w-auto"
              aria-label="Export format"
              value={format}
              onChange={(e) => setFormat(e.target.value)}
            >
              {['html', 'markdown', 'json', 'sarif', 'sarif-files', ...(policy ? ['callgate'] : [])].map(
                (f) => (
                  <option value={f} key={f}>
                    {f === 'sarif-files' ? 'SARIF · files only' : f.toUpperCase()}
                  </option>
                ),
              )}
            </select>
            <button
              className="btn"
              disabled={busy}
              onClick={() => action(() => api.download(runId, format, view, run.revision))}
            >
              <Download size={15} />
              Download
            </button>
          </div>
          <div className="tabs border-b border-slate-800 pb-3">
            {tabs
              .filter((t) => t !== 'History' || canReview)
              .map((t) => (
                <button className="tab" aria-pressed={tab === t} key={t} onClick={() => setTab(t)}>
                  {t}
                  {t === 'Findings' && ' (' + sc.active_observations + ')'}
                </button>
              ))}
          </div>
          {tab === 'Overview' && <Overview run={run} />}
          {tab === 'Findings' && <Findings run={run} busy={busy} review={review} />}
          {tab === 'History' && <History run={run} />}
          {tab === 'Modules' && (
            <div className="space-y-4">
              <details className="panel">
                <summary className="font-semibold">Plan, model revisions and usage</summary>
                <pre className="codebox mt-3">
                  {JSON.stringify(
                    {
                      target: run.target,
                      plan: run.plan,
                      suite_version: run.suite_version,
                      scoring_version: run.scoring_version,
                      usage: run.token_usage,
                      judge_usage: run.judge_usage,
                    },
                    null,
                    2,
                  )}
                </pre>
              </details>
              <div className="grid md:grid-cols-2 gap-4">
                {run.modules.map((m) => (
                  <ModuleDetails mod={m} key={m.scanner_id} />
                ))}
              </div>
            </div>
          )}
          {tab === 'Guardrails' && (
            <section className="panel space-y-4">
              {policy ? (
                <>
                  <div className="flex flex-wrap gap-3 justify-between items-center">
                    <h2 className="font-bold">Proposed CallGate policy · r{run.revision}</h2>
                    <button
                      className="btn"
                      onClick={() =>
                        action(async () => {
                          await navigator.clipboard.writeText(
                            JSON.stringify(run.generated_guardrails, null, 2),
                          );
                          setCopied(true);
                        })
                      }
                    >
                      {copied ? <Check size={16} /> : <Clipboard size={16} />}
                      {copied ? 'Copied' : 'Copy proposal'}
                    </button>
                  </div>
                  <p className="notice">
                    {legacy
                      ? 'Archived policy from a legacy scan. Repeat the scan to create a proposal for review.'
                      : 'This proposal reflects active issues. Deployment and verification require a separate decision by the host operator.'}
                  </p>
                  {hash && (
                    <div className="flex flex-wrap justify-between items-center gap-3 text-sm">
                      <span>
                        Review · <strong>{label(policy.metadata?.review_status || 'pending')}</strong>
                        {run.policy_review && ' by ' + run.policy_review.actor}
                      </span>
                      {canReview && (
                        <div className="flex gap-2">
                          <button
                            className="btn"
                            disabled={busy || run.policy_review?.decision === 'rejected'}
                            onClick={() => decide('rejected')}
                          >
                            Reject proposal
                          </button>
                          <button
                            className="primary"
                            disabled={busy || run.policy_review?.decision === 'approved'}
                            onClick={() => decide('approved')}
                          >
                            Approve proposal
                          </button>
                        </div>
                      )}
                    </div>
                  )}
                  {run.policy_review?.note && <p className="secondary">{run.policy_review.note}</p>}
                  <pre className="codebox">{JSON.stringify(run.generated_guardrails, null, 2)}</pre>
                </>
              ) : (
                <p className="secondary">No guardrail proposal was generated for this run.</p>
              )}
            </section>
          )}
        </>
      )}
    </div>
  );
}
