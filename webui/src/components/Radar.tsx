import type { DomainScore } from '../types';

const axes = [
  ['supply_chain', 'Supply'],
  ['weight_whitebox', 'Weights'],
  ['agent_backdoor', 'Agent'],
  ['alignment_injection', 'Alignment'],
  ['code_privacy', 'Code'],
  ['runtime_guardrails', 'Runtime'],
] as const;

const cx = 168;
const cy = 134;
function point(axis: number, radius: number) {
  const angle = (axis * 2 * Math.PI) / axes.length;
  return {
    x: cx + radius * Math.sin(angle),
    y: cy - radius * Math.cos(angle),
  };
}

function outline(values: number[]) {
  return values
    .map((score, i) => {
      const { x, y } = point(i, 0.89 * score);
      return x + ',' + y;
    })
    .join(' ');
}

export default function DomainRadar({ domains }: { domains: DomainScore[] }) {
  // Match by identity. A missing measurement must never turn into a zero on an axis.
  if (domains.length !== axes.length) return null;
  const scores: number[] = [];
  for (const [id] of axes) {
    const score = domains.find((d) => d.domain === id)?.score;
    if (score == null || !Number.isFinite(score) || score < 0 || score > 100) return null;
    scores.push(score);
  }
  const summary = axes.map(([, name], i) => name + ' ' + scores[i]).join(', ');
  return (
    <svg
      role="img"
      aria-label={'Domain scores out of 100. ' + summary}
      className="w-full max-w-sm mx-auto"
      viewBox="0 0 336 268"
    >
      <title>Domain scores out of 100</title>
      <desc>{summary}</desc>
      {[20, 40, 60, 80, 100].map((level) => (
        <polygon
          key={level}
          points={outline(axes.map(() => level))}
          fill="none"
          stroke={level === 100 ? '#526680' : '#334155'}
        />
      ))}
      {axes.map(([id], i) => {
        const end = point(i, 89);
        return <line key={id} x1={cx} y1={cy} x2={end.x} y2={end.y} stroke="#334155" />;
      })}
      <polygon points={outline(scores)} stroke="#22d3ee" strokeWidth={2} fill="#6366f1" fillOpacity={0.33} />
      {axes.map(([id, name], i) => {
        const dot = point(i, 0.89 * scores[i]);
        const label = point(i, 109);
        const anchor = i === 0 || i === 3 ? 'middle' : i < 3 ? 'start' : 'end';
        return (
          <g key={id} data-domain={id}>
            <title>{name + ' · ' + scores[i] + ' / 100'}</title>
            <circle cx={dot.x} cy={dot.y} r={3.5} fill="#67e8f9" stroke="#0f172a" strokeWidth="1.5" />
            <text x={label.x} y={label.y - 3} textAnchor={anchor} fill="#cbd5e1" fontSize="13">
              {name}
              <tspan x={label.x} dy="16" fontWeight="600" fill="#67e8f9">
                {scores[i]}
              </tspan>
            </text>
          </g>
        );
      })}
    </svg>
  );
}
