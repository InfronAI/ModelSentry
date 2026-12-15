import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { GitCompare, LayoutDashboard, LogOut, PlusCircle, ShieldCheck } from 'lucide-react';
import { api, ApiError, setToken } from './api';
import { DashboardPage } from './pages/DashboardPage';
import { ServiceContext } from './service';
import type { ServiceMetadata } from './types';

const ComparePage = lazy(() => import('./pages/ComparePage').then((m) => ({ default: m.ComparePage })));
const NewScanPage = lazy(() => import('./pages/NewScanPage').then((m) => ({ default: m.NewScanPage })));
const RunDetailPage = lazy(() => import('./pages/RunDetailPage').then((m) => ({ default: m.RunDetailPage })));

function currentRoute() {
  const hash = location.hash.slice(1);
  return /^(new|compare|run\/[A-Za-z0-9_-]+)$/.test(hash) ? hash : 'dashboard';
}

export default function App() {
  const [info, setInfo] = useState<ServiceMetadata | null>(null);
  const [locked, setLocked] = useState(false);
  const [auth, setAuth] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const [route, setRoute] = useState(currentRoute);
  const current = useRef<AbortController>();
  const load = useCallback(async () => {
    current.current?.abort();
    const controller = new AbortController();
    current.current = controller;
    const { signal } = controller;
    setBusy(true);
    setError('');
    try {
      const metadata = await api.getMetadata(signal);
      if (signal.aborted) return;
      setInfo(metadata);
      setLocked(false);
    } catch (err) {
      if (signal.aborted) return;
      if (err instanceof ApiError && err.status === 401) {
        setLocked(true);
        setInfo(null);
        setToken('');
        setError(auth ? 'Access denied. Check your service token.' : '');
      } else setError((err as Error).message);
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }, [auth]);
  useEffect(() => {
    const change = () => {
      setRoute(currentRoute());
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', change);
    return () => {
      window.removeEventListener('hashchange', change);
      current.current?.abort();
    };
  }, []);
  useEffect(() => {
    if (!locked || auth) void load();
  }, [route, load]);
  const go = (target: string) => {
    location.hash = target;
  };
  const open = (id: string) => go('run/' + id);
  const nav = (id: string, title: string, icon: React.ReactNode) => (
    <button
      className="tab max-sm:px-2 max-sm:text-xs"
      aria-pressed={id === route || (id === 'dashboard' && route.startsWith('run/'))}
      onClick={() => go(id)}
    >
      {icon}
      {title}
    </button>
  );
  if (!info)
    return (
      <main className="max-w-md mx-auto p-5 pt-28">
        <div className="panel space-y-4">
          <h1 className="heading flex gap-2 items-center">
            <ShieldCheck className="text-cyan-300" /> ModelSentry
          </h1>
          {error && (
            <p className="notice" role="alert">
              {error}
            </p>
          )}
          {locked ? (
            <form
              className="space-y-4"
              onSubmit={(e) => {
                e.preventDefault();
                const input = e.currentTarget.elements.namedItem('token') as HTMLInputElement;
                setToken(input.value);
                input.value = '';
                if (auth) void load();
                else setAuth(true);
              }}
            >
              <label className="caption">
                Service token
                <input className="field" name="token" type="password" autoComplete="off" required />
              </label>
              <p className="secondary">The token stays in memory for this page only.</p>
              <button className="primary" disabled={busy}>
                Sign in
              </button>
            </form>
          ) : busy ? (
            <p role="status">Connecting…</p>
          ) : (
            <button className="btn" onClick={() => load()}>
              Retry
            </button>
          )}
        </div>
      </main>
    );
  const canScan = ['admin', 'scanner'].includes(info.user.role);
  return (
    <ServiceContext.Provider value={info}>
      <header className="border-b border-slate-800 bg-slate-950/95 sticky top-0 z-20 backdrop-blur">
        <div className="max-w-7xl mx-auto flex flex-wrap gap-2 sm:gap-5 items-center py-2.5 sm:py-3 px-4 sm:px-6">
          <button
            onClick={() => go('dashboard')}
            className="flex items-center gap-2.5 text-base font-extrabold tracking-tight"
          >
            <span className="grid place-items-center rounded-xl w-8 h-8 bg-gradient-to-br from-indigo-400 to-cyan-400 text-slate-950">
              <ShieldCheck size={20} />
            </span>
            ModelSentry
          </button>
          <nav
            className="tabs order-last w-full sm:order-none sm:w-auto max-sm:justify-between"
            aria-label="Main"
          >
            {nav('dashboard', 'Dashboard', <LayoutDashboard size={15} />)}
            {canScan && nav('new', 'New Scan', <PlusCircle size={15} />)}
            {nav('compare', 'Compare', <GitCompare size={15} />)}
          </nav>
          <div className="ml-auto flex items-center gap-3">
            <span className="text-xs text-slate-400">
              {info.user.role} · v{info.version}
            </span>
            {auth && (
              <button
                aria-label="Sign out"
                title="Sign out"
                onClick={() => {
                  current.current?.abort();
                  setToken('');
                  setAuth(false);
                  setLocked(true);
                  setInfo(null);
                  setBusy(false);
                }}
              >
                <LogOut size={17} />
              </button>
            )}
          </div>
        </div>
      </header>
      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-6 sm:py-8">
        {error && (
          <div role="alert" className="notice mb-5">
            {error}{' '}
            <button className="underline" onClick={() => load()}>
              Retry
            </button>
          </div>
        )}
        <Suspense
          fallback={
            <p className="secondary" role="status">
              Loading view…
            </p>
          }
        >
          {route === 'dashboard' && <DashboardPage onSelectRun={open} onNavigateNew={() => go('new')} />}
          {route === 'new' &&
            (canScan ? (
              <NewScanPage onScanComplete={open} />
            ) : (
              <p className="notice">Your role cannot start a scan.</p>
            ))}
          {route.startsWith('run/') && (
            <RunDetailPage key={route} runId={route.slice(4)} onBack={() => go('dashboard')} />
          )}
          {route === 'compare' && <ComparePage />}
        </Suspense>
      </main>
    </ServiceContext.Provider>
  );
}
