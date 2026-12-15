import { useEffect, useState } from 'react';
import { api } from './api';
import type { RunPage } from './types';

export function useRunPage({
  limit = 100,
  offset = 0,
  query = '',
  status = 'all',
  live = false,
  enabled = true,
}: {
  limit?: number;
  offset?: number;
  query?: string;
  status?: string;
  live?: boolean;
  enabled?: boolean;
} = {}) {
  const [snapshot, setSnapshot] = useState<{ key: string; page: RunPage }>();
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [version, bump] = useState(0);
  const key = JSON.stringify([limit, offset, query, status]);
  const refresh = () => bump((v) => v + 1);
  useEffect(() => {
    if (!enabled) return;
    const ctrl = new AbortController();
    const signal = ctrl.signal;
    let next: number | undefined;
    setLoading(true);
    setError('');
    const timer = window.setTimeout(
      async () => {
        try {
          const page = await api.listRuns(signal, limit, offset, query, status);
          if (signal.aborted) return;
          setSnapshot({ key, page });
          if (live && page.summary.running) next = window.setTimeout(refresh, 2500);
        } catch (err) {
          if (!signal.aborted) setError((err as Error).message);
        } finally {
          if (!signal.aborted) setLoading(false);
        }
      },
      query ? 180 : 0,
    );
    return () => {
      ctrl.abort();
      window.clearTimeout(timer);
      window.clearTimeout(next);
    };
  }, [key, version, enabled, limit, offset, query, status, live]);
  return {
    summary: snapshot?.page.summary,
    page: snapshot?.key === key ? snapshot.page : undefined,
    error,
    loading: enabled && loading,
    refresh,
  };
}
