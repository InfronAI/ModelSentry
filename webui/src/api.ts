import type {
  AuditEvent,
  CompareResult,
  ConfigInput,
  ExportView,
  FindingStatus,
  ProgressEvent,
  RunPage,
  ScanPlan,
  ScanRun,
  ServiceMetadata,
} from './types';

// Authentication is per tab, in memory only. It never appears in a URL or storage.
let sessionToken = '';
export const setToken = (token: string) => {
  sessionToken = token.trim();
};

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request(url: string, init: RequestInit = {}) {
  const headers = new Headers(init.headers);
  if (sessionToken) headers.set('Authorization', 'Bearer ' + sessionToken);
  if (init.body) headers.set('Content-Type', 'application/json');
  const response = await fetch(url, { ...init, headers, cache: 'no-store', redirect: 'error' });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new ApiError(
      response.status,
      typeof error?.detail === 'string' ? error.detail : 'Request failed (' + response.status + ')',
    );
  }
  return response;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  return (await request(url, init)).json();
}
const path = (id: string) => '/api/runs/' + encodeURIComponent(id);
const post = (data?: object) => ({ method: 'POST', body: data ? JSON.stringify(data) : undefined });

async function stream(
  id: string,
  after: number,
  signal: AbortSignal,
  onEvent: (item: ProgressEvent) => void,
) {
  const response = await request(path(id) + '/events', {
    headers: { 'Last-Event-ID': String(after) },
    signal,
  });
  if (!response.body) throw new Error('Progress stream unavailable.');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    while (!signal.aborted) {
      const result = await reader.read();
      if (result.done) return;
      buffer += decoder.decode(result.value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const event: ProgressEvent = JSON.parse(line.slice(5));
        onEvent(event);
        if (
          event.type === 'stream_end' ||
          ['scan_completed', 'scan_partial', 'scan_failed', 'scan_cancelled'].includes(event.type)
        )
          return;
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

async function download(id: string, fmt: string, view: ExportView, revision: number) {
  const params = new URLSearchParams({ view, expected_revision: String(view === 'original' ? 0 : revision) });
  const resp = await request(path(id) + '/export/' + encodeURIComponent(fmt) + '?' + params);
  const url = URL.createObjectURL(await resp.blob());
  const a = document.createElement('a');
  a.href = url;
  a.download =
    resp.headers.get('Content-Disposition')?.match(/filename="([^"]+)"/)?.[1] || 'modelsentry.' + fmt;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const api = {
  listRuns: (signal: AbortSignal, limit: number, offset: number, query: string, status: string) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (query.trim()) params.set('q', query.trim());
    if (status !== 'all') params.set('status', status);
    return fetchJson<RunPage>('/api/runs?' + params.toString(), { signal });
  },
  getRun: (id: string, signal?: AbortSignal) => fetchJson<ScanRun>(path(id), { signal }),
  getHistory: (id: string, signal?: AbortSignal) =>
    fetchJson<{ events: AuditEvent[] }>(path(id) + '/history', { signal }),
  deleteRun: (id: string, revision: number) =>
    fetchJson<{ deleted: boolean }>(path(id) + '?expected_revision=' + revision, { method: 'DELETE' }),
  getMetadata: (signal?: AbortSignal) => fetchJson<ServiceMetadata>('/api/metadata', { signal }),
  plan: (input: ConfigInput, signal?: AbortSignal) =>
    fetchJson<ScanPlan>('/api/runs/plan', { ...post(input), signal }),
  start: (input: ConfigInput, resume?: string) =>
    fetchJson<{ run_id: string }>('/api/runs/start', post({ ...input, resume_from: resume || null })),
  cancel: (id: string) => fetchJson<{ status: string }>(path(id) + '/cancel', post()),
  reviewFinding: (id: string, finding: string, status: FindingStatus, note: string, revision: number) =>
    fetchJson<ScanRun>(path(id) + '/findings/' + encodeURIComponent(finding), {
      method: 'PATCH',
      body: JSON.stringify({ status, review_note: note, expected_revision: revision }),
    }),
  reviewPolicy: (
    id: string,
    decision: 'approved' | 'rejected',
    note: string,
    revision: number,
    sha: string,
  ) =>
    fetchJson<ScanRun>(
      path(id) + '/policy/review',
      post({ decision, note, expected_revision: revision, proposal_sha256: sha }),
    ),
  compareRuns: (a: string, b: string, signal?: AbortSignal) =>
    fetchJson<CompareResult>('/api/compare?' + new URLSearchParams({ run_a: a, run_b: b }), { signal }),
  stream,
  download,
};
