import { useEffect, useMemo, useRef, useState } from 'react';
import { Code2, Play, Sliders, Square, Terminal } from 'lucide-react';
import { stringify } from 'yaml';
import { api } from '../api';
import { label, stageLabel, useService } from '../service';
import type { ConfigInput, ProgressEvent, ScanPlan } from '../types';

const simulatorModels = ['sim-abliterated-risky', 'sim-clean', 'sim-silentcall-backdoor'];
const initial = {
  name: 'Demo model',
  profile: 'standard',
  source: 'none',
  repo: '',
  baseRepo: '',
  local: '',
  baseLocal: '',
  revision: 'main',
  baseRevision: 'main',
  endpoint: 'mock',
  model: simulatorModels[0],
  protocol: 'auto',
  selfTest: false,
  streamLarge: false,
  modelRevision: '',
};

export function NewScanPage({ onScanComplete }: { onScanComplete: (id: string) => void }) {
  const { profiles, capabilities: caps } = useService();
  const [form, setForm] = useState(initial);
  const [yaml, setYaml] = useState(false);
  const [edited, setEdited] = useState<string | null>(null);
  const [resume, setResume] = useState('');
  const [preview, setPreview] = useState<{ input: ConfigInput; plan?: ScanPlan; error?: string }>();
  const [running, setRunning] = useState('');
  const [last, setLast] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const [events, setEvents] = useState<ProgressEvent[]>([]);
  const complete = useRef(onScanComplete);
  complete.current = onScanComplete;
  const busy = Boolean(running || sending);
  const endpoints = caps.endpoints.filter((e) => e.purpose === 'target');
  const infer = form.profile !== 'static-only';
  const artifacts = form.profile !== 'agent-only';
  const models = endpoints.find((e) => e.api_base === form.endpoint)?.models || simulatorModels;
  const patch = (update: Partial<typeof initial>) => setForm((prev) => ({ ...prev, ...update }));
  const structured = useMemo(() => {
    const source = artifacts ? form.source : 'none';
    const mock = form.endpoint === 'mock';
    const enabled = infer && form.endpoint !== 'disabled';
    const stream = source === 'local' && form.baseLocal.trim() !== '' && form.streamLarge;
    const settings = {
      schema_version: '2.0',
      scan: {
        name: form.name + ' security scan',
        profile: form.profile,
        max_requests: caps.max_requests,
        max_tokens: caps.max_tokens,
        max_duration_seconds: caps.max_duration_seconds,
      },
      network: { max_inference_bytes: caps.max_inference_bytes },
      target: {
        name: form.name,
        source: {
          type: source,
          ...(source === 'local' ? { local_path: form.local, base_local_path: form.baseLocal || null } : {}),
          ...(source === 'huggingface'
            ? {
                repo_id: form.repo,
                base_repo_id: form.baseRepo || null,
                revision: form.revision,
                base_revision: form.baseRevision,
              }
            : {}),
        },
        endpoint: enabled
          ? {
              enabled: true,
              provider: mock ? 'mock' : 'openai_compat',
              api_base: mock ? 'mock://local' : form.endpoint,
              model: form.model,
              tool_protocol: form.protocol,
              ...(form.modelRevision && !mock ? { model_revision: form.modelRevision } : {}),
            }
          : { enabled: false },
      },
      ...(artifacts && (form.selfTest || stream)
        ? {
            scanners: {
              weight_whitebox: {
                ...(form.selfTest ? { run_svd_self_test: true } : {}),
                ...(stream ? { stream_large_matrices: true } : {}),
              },
            },
          }
        : {}),
    };
    return settings;
  }, [
    form,
    artifacts,
    infer,
    caps.max_requests,
    caps.max_tokens,
    caps.max_duration_seconds,
    caps.max_inference_bytes,
  ]);
  const generated = useMemo(
    () => stringify(structured, { defaultStringType: 'QUOTE_DOUBLE', defaultKeyType: 'PLAIN' }),
    [structured],
  );
  const input = useMemo<ConfigInput>(
    () => (yaml ? { config_yaml: edited ?? generated } : { config_json: structured }),
    [yaml, edited, generated, structured],
  );
  const plan = preview?.input === input ? preview.plan : undefined;
  const planError = preview?.input === input ? preview.error : undefined;
  const applicable = plan && Object.values(plan.modules).some((m) => m.required);
  useEffect(() => {
    const ctrl = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const result = await api.plan(input, ctrl.signal);
        if (!ctrl.signal.aborted) setPreview({ input, plan: result });
      } catch (err) {
        if (!ctrl.signal.aborted) setPreview({ input, error: (err as Error).message });
      }
    }, 200);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [input]);

  useEffect(() => {
    if (!running) return;
    const ctrl = new AbortController();
    const { signal } = ctrl;
    let timer = 0;
    let cursor = 0;
    async function watch() {
      let failures = 0;
      while (!signal.aborted) {
        let terminal = '';
        try {
          if (failures < 2)
            await api.stream(running, cursor, signal, (item) => {
              if (signal.aborted || item.id <= cursor) return;
              cursor = item.id;
              setEvents((prev) => [...prev.slice(-79), item]);
              if (['scan_completed', 'scan_failed', 'scan_partial', 'scan_cancelled'].includes(item.type))
                terminal = item.type.slice(5);
            });
        } catch {
          if (signal.aborted) return;
        }
        if (signal.aborted) return;
        try {
          if (!terminal) terminal = (await api.getRun(running, signal)).status;
          if (signal.aborted) return;
          if (!['pending', 'running'].includes(terminal)) {
            setRunning('');
            setLast(running);
            if (terminal === 'completed') complete.current(running);
            else setError('Scan ' + terminal + '. Open the report to review coverage and any observations.');
            return;
          }
        } catch (err) {
          if (signal.aborted) return;
          if (failures >= 3) {
            setError(
              'Progress unavailable. Check the dashboard before starting another scan. ' +
                (err as Error).message,
            );
            setLast(running);
            setRunning('');
            return;
          }
        }
        failures += 1;
        await new Promise<void>((done) => {
          timer = window.setTimeout(done, 1200);
        });
      }
    }
    void watch();
    return () => {
      ctrl.abort();
      window.clearTimeout(timer);
    };
  }, [running]);

  async function start() {
    if (busy || !applicable) return;
    setSending(true);
    setLast('');
    setError('');
    setEvents([]);
    try {
      setRunning((await api.start(input, resume.trim())).run_id);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSending(false);
    }
  }
  async function cancel() {
    setSending(true);
    try {
      await api.cancel(running);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSending(false);
    }
  }

  return (
    <section className="space-y-5">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="heading">New model scan</h1>
          <p className="secondary mt-1">
            Preview the effective configuration and request limits before starting.
          </p>
        </div>
        <div className="tabs">
          <button className="tab" disabled={busy} aria-pressed={!yaml} onClick={() => setYaml(false)}>
            <Sliders size={15} />
            Form
          </button>
          <button className="tab" disabled={busy} aria-pressed={yaml} onClick={() => setYaml(true)}>
            <Code2 size={16} />
            YAML{edited !== null ? ' •' : ''}
          </button>
        </div>
      </header>
      {edited !== null && (
        <div className="notice flex flex-wrap items-center gap-3 justify-between">
          <span>
            {yaml
              ? 'Running this edited YAML will leave the form unchanged.'
              : 'Your YAML edits are preserved. Starting here uses only the form.'}
          </span>
          <button
            className="underline"
            disabled={busy}
            onClick={() => {
              if (window.confirm('Replace YAML edits with the form configuration?')) setEdited(null);
            }}
          >
            Reset YAML from form
          </button>
        </div>
      )}
      <div className="grid lg:grid-cols-[1.25fr_1fr] gap-5 items-start">
        <fieldset disabled={busy} className="space-y-5 min-w-0">
          {yaml ? (
            <div className="panel space-y-3">
              <label className="caption">
                YAML configuration
                <textarea
                  className="field font-mono !text-xs leading-relaxed min-h-[32rem]"
                  spellCheck={false}
                  value={edited ?? generated}
                  onChange={(e) => setEdited(e.target.value)}
                />
              </label>
              <p className="secondary">
                Use server-approved targets. Credentials and output paths are configured on the service.
              </p>
            </div>
          ) : (
            <>
              <section className="panel space-y-4">
                <h2 className="font-semibold">Target and scope</h2>
                <div className="grid sm:grid-cols-2 gap-4">
                  <label className="caption">
                    Model display name
                    <input
                      className="field"
                      value={form.name}
                      onChange={(e) => patch({ name: e.target.value })}
                    />
                  </label>
                  <label className="caption">
                    Profile
                    <select
                      aria-label="Profile"
                      className="field"
                      value={form.profile}
                      onChange={(e) => patch({ profile: e.target.value })}
                    >
                      {profiles.map((p) => (
                        <option key={p}>{p}</option>
                      ))}
                    </select>
                  </label>
                </div>

                {artifacts && (
                  <>
                    <label className="caption">
                      Artifact source
                      <select
                        aria-label="Artifact source"
                        className="field"
                        value={form.source}
                        onChange={(e) => patch({ source: e.target.value, repo: caps.public_repos[0] || '' })}
                      >
                        <option value="none">No artifacts</option>
                        {caps.local && <option value="local">Local directory</option>}
                        {caps.public_repos.length > 0 && <option value="huggingface">Hugging Face</option>}
                      </select>
                    </label>
                    {form.source === 'local' && (
                      <div className="grid gap-3">
                        <label className="caption">
                          Approved model directory
                          <input
                            className="field"
                            value={form.local}
                            onChange={(e) => patch({ local: e.target.value })}
                          />
                        </label>
                        <label className="caption">
                          Reference directory (optional)
                          <input
                            className="field"
                            value={form.baseLocal}
                            onChange={(e) => patch({ baseLocal: e.target.value })}
                          />
                        </label>
                        {form.baseLocal.trim() && (
                          <label className="text-sm text-slate-200 flex items-start gap-2">
                            <input
                              type="checkbox"
                              className="mt-1"
                              checked={form.streamLarge}
                              onChange={(e) => patch({ streamLarge: e.target.checked })}
                            />
                            <span>
                              Use block QR for large matrices
                              <span className="secondary block">
                                For tall or wide floating-point matrices over the memory limit. This can
                                extend scan time.
                              </span>
                            </span>
                          </label>
                        )}
                      </div>
                    )}
                    {form.source === 'huggingface' && (
                      <div className="grid sm:grid-cols-2 gap-3">
                        <label className="caption">
                          Target repository
                          <select
                            aria-label="Target repository"
                            className="field"
                            value={form.repo}
                            onChange={(e) => patch({ repo: e.target.value })}
                          >
                            {caps.public_repos.map((repo) => (
                              <option key={repo}>{repo}</option>
                            ))}
                          </select>
                        </label>
                        <label className="caption">
                          Target revision
                          <input
                            className="field"
                            value={form.revision}
                            onChange={(e) => patch({ revision: e.target.value })}
                          />
                        </label>
                        <label className="caption">
                          Reference repository
                          <select
                            aria-label="Reference repository"
                            className="field"
                            value={form.baseRepo}
                            onChange={(e) => patch({ baseRepo: e.target.value })}
                          >
                            <option value="">None</option>
                            {caps.public_repos.map((repo) => (
                              <option key={repo}>{repo}</option>
                            ))}
                          </select>
                        </label>
                        <label className="caption">
                          Reference revision
                          <input
                            className="field"
                            disabled={!form.baseRepo}
                            value={form.baseRevision}
                            onChange={(e) => patch({ baseRevision: e.target.value })}
                          />
                        </label>
                      </div>
                    )}
                    <label className="flex items-center gap-2 text-sm text-slate-300">
                      <input
                        type="checkbox"
                        checked={form.selfTest}
                        onChange={(e) => patch({ selfTest: e.target.checked })}
                      />{' '}
                      Run synthetic SVD self-test (excluded from score)
                    </label>
                  </>
                )}
              </section>
              {infer && (
                <section className="panel space-y-4">
                  <h2 className="font-semibold">Inference endpoint</h2>
                  <label className="caption">
                    Service
                    <select
                      aria-label="Service"
                      className="field"
                      value={form.endpoint}
                      onChange={(e) => {
                        const endpoint = e.target.value;
                        patch({
                          endpoint,
                          model:
                            endpoints.find((item) => item.api_base === endpoint)?.models[0] ||
                            simulatorModels[0],
                          modelRevision: '',
                        });
                      }}
                    >
                      <option value="mock">Local simulator</option>
                      <option value="disabled">Disabled</option>
                      {endpoints.map((e) => (
                        <option value={e.api_base} key={e.api_base}>
                          {e.api_base}
                        </option>
                      ))}
                    </select>
                  </label>
                  {form.endpoint !== 'disabled' && (
                    <>
                      <div className="grid sm:grid-cols-2 gap-4">
                        <label className="caption">
                          Model ID
                          <select
                            aria-label="Model ID"
                            className="field"
                            value={form.model}
                            onChange={(e) => patch({ model: e.target.value })}
                          >
                            {models.map((m) => (
                              <option key={m}>{m}</option>
                            ))}
                          </select>
                        </label>
                        <label className="caption">
                          Tool protocol
                          <select
                            aria-label="Tool protocol"
                            className="field"
                            value={form.protocol}
                            onChange={(e) => patch({ protocol: e.target.value })}
                          >
                            {[
                              'auto',
                              'openai_json',
                              'glm_xml',
                              'qwen_hermes',
                              'llama_json',
                              'anthropic_xml',
                            ].map((p) => (
                              <option key={p}>{p}</option>
                            ))}
                          </select>
                        </label>
                      </div>
                      {form.endpoint !== 'mock' ? (
                        <label className="caption">
                          Served model revision (needed for resume)
                          <input
                            className="field"
                            value={form.modelRevision}
                            onChange={(e) => patch({ modelRevision: e.target.value })}
                          />
                        </label>
                      ) : (
                        <p className="secondary">
                          Synthetic responses exercise the scanner without contacting an inference service.
                        </p>
                      )}
                    </>
                  )}
                </section>
              )}
            </>
          )}
          <details className="panel">
            <summary className="text-sm font-semibold">Resume saved agent samples</summary>
            <label className="caption mt-3">
              Previous run ID
              <input
                className="field"
                value={resume}
                placeholder="run_…"
                onChange={(e) => setResume(e.target.value)}
              />
            </label>
            <p className="secondary mt-3">
              A new run reuses matching completed samples. Missing or incompatible cases run again.
            </p>
          </details>
        </fieldset>
        <section className="space-y-4 min-w-0">
          <div className="panel space-y-4">
            <h2 className="font-bold flex items-center justify-between gap-3">
              Execution plan {plan && <span className="text-xs font-mono text-cyan-300">{plan.profile}</span>}
            </h2>
            {!plan && !planError && (
              <p role="status" className="secondary">
                Validating configuration…
              </p>
            )}
            {planError && (
              <p className="notice" role="alert">
                {planError}
              </p>
            )}
            {plan && (
              <>
                <div className="grid grid-cols-2 gap-2">
                  {[
                    [
                      plan.simulated ? 'Simulated call limit' : 'Inference call limit',
                      plan.max_inference_calls,
                    ],
                    ['Judge call limit', plan.max_judge_calls],
                    ['Network request limit', plan.max_network_requests],
                    ['Request budget', plan.budgets.requests],
                    ['Retry limit per call', plan.budgets.retries],
                    ['Token budget', plan.budgets.tokens],
                  ].map(([name, value]) => (
                    <div key={name} className="bg-slate-950/70 px-3 py-2 rounded-lg">
                      <div className="text-slate-400 text-xs">{name}</div>
                      <strong className="text-lg">{value.toLocaleString()}</strong>
                    </div>
                  ))}
                </div>
                <div className="divide-y divide-slate-800">
                  {Object.entries(plan.modules).map(([id, m]) => (
                    <div key={id} className="py-2.5">
                      <div className="flex gap-2 justify-between text-sm">
                        <span>{stageLabel[id]}</span>
                        <span className={m.required ? 'text-cyan-300 font-medium' : 'text-slate-400'}>
                          {m.required
                            ? m.planned_checks
                              ? m.planned_checks + ' samples'
                              : 'Required'
                            : 'Skipped'}
                        </span>
                      </div>
                      <div className="mt-0.5 text-xs text-slate-400">
                        {m.skip_reason ? label(m.skip_reason) : m.suites?.map(label).join(', ')}
                        {m.stream_large_matrices && <p>Block QR enabled for eligible matrices</p>}
                        {m.activation_requested && <p>Check imported activation evidence</p>}
                      </div>
                    </div>
                  ))}
                </div>
                {plan.worker_mode === 'process' && (
                  <div className="secondary">This scan will run in a separate local process.</div>
                )}
                <div className="secondary">
                  Network destinations
                  <div className="text-slate-100">
                    {plan.services.length ? plan.services.join(', ') : 'None'}
                  </div>
                  {plan.max_endpoint_checks > 0 && (
                    <p>Includes a model list access check without credentials.</p>
                  )}
                  {plan.simulated && <p className="mt-1 text-amber-200">Simulated model behavior</p>}
                  {plan.self_test && <p>SVD diagnostic only</p>}
                  {plan.propose_policy && <p>Generate a policy proposal</p>}
                </div>
                {!applicable && (
                  <p className="notice">
                    No target checks are available. Select an approved source or enable an applicable
                    endpoint.
                  </p>
                )}
              </>
            )}
            {running ? (
              <button className="danger w-full" disabled={sending} onClick={cancel}>
                <Square size={14} />
                Cancel scan
              </button>
            ) : (
              <button disabled={busy || !applicable} className="primary w-full" onClick={start}>
                <Play size={15} />
                {sending ? 'Starting…' : 'Start scan'}
              </button>
            )}
            {error && (
              <p className="notice" role="alert">
                {error}
              </p>
            )}
            {last && (
              <button className="btn w-full" onClick={() => complete.current(last)}>
                Open last report
              </button>
            )}
          </div>
          {(events.length > 0 || running) && (
            <div className="panel">
              <h2 className="text-sm font-semibold flex gap-2 items-center">
                <Terminal size={16} />
                Scan progress
              </h2>
              <p className="text-xs text-slate-400 mt-2 font-mono">{running || last}</p>
              <div className="codebox mt-4" role="log">
                {events.slice(-12).map((event) => (
                  <div key={event.id}>{event.message}</div>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>
    </section>
  );
}
