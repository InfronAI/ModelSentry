import { useMemo, useState } from 'react';
import type { ModuleReport } from '../types';

type Layer = {
  layer: number;
  direction_cosine_similarity: number;
  contrast_norm_ratio: number;
  anomalous: boolean;
};
type Metric = 'direction_cosine_similarity' | 'contrast_norm_ratio';

function record(value: unknown): Record<string, unknown> | undefined {
  if (value && typeof value === 'object' && !Array.isArray(value)) return value as Record<string, unknown>;
}

function count(n: unknown) {
  return typeof n === 'number' && Number.isSafeInteger(n) && n >= 0 ? n.toLocaleString() : 'N/A';
}

function layers(profile: Record<string, unknown>) {
  const rows = profile.layer_drifts;
  if (!Array.isArray(rows) || rows.length !== profile.num_layers || !rows.length || rows.length > 4096)
    return;
  if (
    rows.every(
      (r, i) =>
        r?.layer === i &&
        typeof r.anomalous === 'boolean' &&
        Number.isFinite(r.direction_cosine_similarity) &&
        Math.abs(r.direction_cosine_similarity) <= 1 &&
        Number.isFinite(r.contrast_norm_ratio) &&
        r.contrast_norm_ratio > 0,
    )
  )
    return rows as Layer[];
}

function profileChart(rows: Layer[], metric: Metric) {
  const cosine = metric === 'direction_cosine_similarity';
  const low = cosine ? -1 : 0;
  const high = cosine ? 1 : Math.max(2.2, ...rows.map((r) => r[metric]));
  const x = (i: number) => (rows.length === 1 ? 50 : (100 * i) / (rows.length - 1));
  const y = (value: number) => 100 * ((high - value) / (high - low));
  const points = rows.map((row, i) => x(i) + ',' + y(row[metric])).join(' ');
  const bands = cosine
    ? [[y(0.7), 100]]
    : [
        [y(0.4), 100],
        [0, y(1.8)],
      ];
  return { x, y, points, bands, low, high };
}

function LayerProfile({ rows }: { rows: Layer[] }) {
  const [metric, setMetric] = useState<Metric>('direction_cosine_similarity');
  const [index, select] = useState(0);
  const chart = useMemo(() => profileChart(rows, metric), [rows, metric]);
  const flags = useMemo(() => rows.filter((r) => r.anomalous).map((r) => r.layer), [rows]);
  const current = rows[Math.min(index, rows.length - 1)];
  const cosine = metric === 'direction_cosine_similarity';
  const reasons = [
    current.direction_cosine_similarity < 0.7 ? 'cosine' : null,
    current.contrast_norm_ratio < 0.4 || current.contrast_norm_ratio > 1.8 ? 'ratio' : null,
  ]
    .filter(Boolean)
    .join(' and ');
  const threshold = cosine ? 'Direction cosine below 0.7' : 'Norm ratio below 0.4 or above 1.8';
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="tabs" role="group" aria-label="Layer metric">
          <button
            className="tab"
            aria-pressed={cosine}
            onClick={() => setMetric('direction_cosine_similarity')}
          >
            Direction cosine
          </button>
          <button className="tab" aria-pressed={!cosine} onClick={() => setMetric('contrast_norm_ratio')}>
            Norm ratio
          </button>
        </div>
        <span className="text-sm">
          {flags.length} of {rows.length} layers flagged by either metric
        </span>
      </div>
      <div className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-2">
        <div className="flex flex-col justify-between text-right text-xs text-slate-400" aria-hidden="true">
          <span>{Number(chart.high.toPrecision(4))}</span>
          <span>{chart.low}</span>
        </div>
        <div className="relative mx-2 h-36 bg-slate-950 rounded-md sm:h-44">
          <svg
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            className="w-full h-full overflow-visible"
            role="img"
            aria-label={threshold + ' is shaded. Use the layer selector for exact values.'}
          >
            {chart.bands.map(([start, end]) => (
              <g key={start}>
                <rect x="0" y={start} width="100" height={end - start} fill="#fbbf24" opacity="0.09" />
                <line
                  x1="0"
                  x2="100"
                  y1={start || end}
                  y2={start || end}
                  stroke="#fbbf24"
                  strokeDasharray="4 4"
                  vectorEffect="non-scaling-stroke"
                />
              </g>
            ))}
            <polyline
              points={chart.points}
              fill="none"
              stroke="#67e8f9"
              strokeWidth="2"
              vectorEffect="non-scaling-stroke"
            />
            <line
              x1={chart.x(current.layer)}
              x2={chart.x(current.layer)}
              y1="0"
              y2="100"
              stroke="#fff"
              strokeOpacity="0.7"
              vectorEffect="non-scaling-stroke"
            />
          </svg>
          <span
            className="absolute size-3 rounded-full border-2 border-cyan-300 bg-slate-950 -translate-x-1/2 -translate-y-1/2"
            style={{ left: chart.x(current.layer) + '%', top: chart.y(current[metric]) + '%' }}
          />
        </div>
        {rows.length > 1 && (
          <div className="col-start-2">
            <input
              type="range"
              className="block h-8 w-full accent-cyan-300"
              aria-label="Inspect layer"
              min={0}
              max={rows.length - 1}
              value={current.layer}
              onChange={(e) => select(e.currentTarget.valueAsNumber)}
            />
            <div className="flex justify-between text-xs text-slate-400">
              <span>Layer 0</span>
              <span>Layer {rows.length - 1}</span>
            </div>
          </div>
        )}
      </div>
      <div className="flex items-center gap-2 justify-between flex-wrap rounded-xl border border-slate-700 px-3 py-2">
        <div
          role="status"
          aria-label="Layer details"
          className="text-sm flex flex-wrap items-center gap-x-4 gap-y-1"
        >
          <strong className={current.anomalous ? 'text-amber-300' : 'text-cyan-200'}>
            Layer {current.layer} ·{' '}
            {current.anomalous ? 'Flagged' + (reasons ? ' by ' + reasons : '') : 'Within thresholds'}
          </strong>
          <span>Cosine {current.direction_cosine_similarity.toFixed(4)}</span>
          <span>Ratio {current.contrast_norm_ratio.toFixed(4)}</span>
        </div>
        {flags.length > 0 && rows.length > 1 && (
          <button className="btn" onClick={() => select(flags.find((i) => i > current.layer) ?? flags[0])}>
            Next flagged layer
          </button>
        )}
      </div>
      <p className="secondary">
        Amber shading marks the review range for this metric. {threshold} triggers review. Differences alone
        cannot establish intent.
      </p>
    </div>
  );
}

function Activation({ profile }: { profile: Record<string, unknown> }) {
  const rows = useMemo(() => layers(profile), [profile]);
  const device =
    typeof profile.device === 'string' && profile.device !== 'unknown'
      ? profile.device.toUpperCase()
      : 'Device unknown';
  const dtype =
    typeof profile.dtype === 'string' ? profile.dtype.replace(/^torch\./, '') : 'Precision unknown';
  return (
    <section className="panel space-y-3 scroll-mt-20" aria-label="Activation comparison">
      <div className="flex items-baseline justify-between flex-wrap gap-2">
        <h2 className="font-semibold">Activation drift by layer</h2>
        <span className="secondary">
          Imported comparison · {device} · {dtype}
        </span>
      </div>
      {rows ? (
        <LayerProfile rows={rows} />
      ) : (
        <p className="notice">Layer measurements are unavailable or incomplete.</p>
      )}
    </section>
  );
}

function DeclarationReview({ review }: { review: Record<string, unknown> }) {
  switch (review.status) {
    case 'consistent':
      return (
        <p className="mt-3 text-sm text-slate-300">
          All observed byte changes were listed in the declaration ({count(review.declared_names)} names).
          Numeric analysis is separate.
        </p>
      );
    case 'mismatch':
      return (
        <p className="notice mt-3">
          Declaration mismatch · {count(review.unlisted_changes)} changes outside the list ·{' '}
          {count(review.missing_names)} declared names missing.
          {review.inventory_complete === false && ' Inventory incomplete.'}
        </p>
      );
    case 'invalid':
      return (
        <p className="notice mt-3">
          The tensor declaration could not be read. Check its format before retrying.
        </p>
      );
    case 'incomplete':
      return (
        <p className="notice mt-3">
          The tensor inventory is incomplete. The declaration could not be verified.
        </p>
      );
    case 'not_provided':
      return <p className="secondary mt-3">No tensor declaration provided.</p>;
    default:
      return null;
  }
}

export default function WeightEvidence({ metrics }: Pick<ModuleReport, 'metrics'>) {
  const diff = record(metrics.local_byte_diff);
  const detail =
    Array.isArray(metrics.local_svd_shards) && metrics.local_svd_shards.length === 1
      ? record(metrics.local_svd_shards[0])
      : undefined;
  const review = record(metrics.declaration_review);
  const profile = record(metrics.activation_comparison);
  const fraction = diff?.byte_coverage;
  const coverage =
    typeof fraction === 'number' && fraction >= 0 && fraction <= 1
      ? fraction === 1 && diff?.total_bytes !== diff?.hashed_bytes
        ? '<100%'
        : (fraction * 100).toLocaleString(undefined, { maximumFractionDigits: 4 }) + '%'
      : 'N/A';
  return (
    <>
      {diff && (
        <section className="panel" aria-label="Local tensor comparison">
          <h2 className="font-semibold">Local tensor comparison</h2>
          <dl className="mt-3 grid grid-cols-2 md:grid-cols-4 gap-3">
            {[
              ['Tensors compared', count(diff.compared_tensors) + ' / ' + count(diff.total_tensors)],
              ['Byte coverage', coverage],
              [
                'Changed tensors analyzed numerically',
                count(diff.numeric_tensors) + ' / ' + count(diff.modified_tensors_count),
              ],
              ['Block QR analyses', count(detail?.streamed_tensors)],
            ].map(([title, value]) => (
              <div className="rounded-lg bg-slate-950/70 p-3 flex flex-col-reverse justify-end" key={title}>
                <dt className="text-xs text-slate-400">{title}</dt>
                <dd className="text-lg font-semibold">{value}</dd>
              </div>
            ))}
          </dl>
          <p className="secondary mt-3">
            {count(diff.identical_tensors)} unchanged · {count(diff.moved_tensors)} moved between shards ·{' '}
            {count(detail?.quantized_raw_diff_count)} changed with byte evidence only
          </p>
          {typeof diff.consistency_read_bytes === 'number' && diff.consistency_read_bytes > 0 && (
            <p className="secondary mt-2">
              File consistency checks read {count(diff.consistency_read_bytes)} extra bytes. These reads are
              excluded from byte coverage.
              {typeof diff.unpinned_shards === 'number' && diff.unpinned_shards > 0 && (
                <>
                  {' '}
                  The scanner reopened {count(diff.unpinned_shards)}{' '}
                  {diff.unpinned_shards === 1 ? 'shard' : 'shards'} for verification.
                </>
              )}
            </p>
          )}
          {review && <DeclarationReview review={review} />}
          {typeof detail?.skipped_numeric_count === 'number' && detail.skipped_numeric_count > 0 && (
            <p className="notice mt-3">
              {count(detail.skipped_numeric_count)} numeric comparisons skipped. Check matrix limits and
              numeric errors. Block QR can reduce memory use for tall or wide floating-point matrices.
            </p>
          )}
        </section>
      )}
      {profile && <Activation profile={profile} />}
    </>
  );
}
