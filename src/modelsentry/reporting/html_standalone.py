"""Zero-Dependency Standalone Offline Interactive HTML Report Generator.

Generates a single self-contained `report.html` for local review. Check retained evidence before sharing.
"""

from __future__ import annotations

import base64
import hashlib
import html
from pathlib import Path

from modelsentry.core.files import atomic_write
from modelsentry.schema import ScanRun

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'sha256-__SCRIPT_HASH__'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64' fill='none'%3E%3Cdefs%3E%3ClinearGradient id='g' x1='6' y1='4' x2='58' y2='60' gradientUnits='userSpaceOnUse'%3E%3Cstop offset='0%25' stop-color='%236366f1'/%3E%3Cstop offset='100%25' stop-color='%2322d3ee'/%3E%3C/linearGradient%3E%3C/defs%3E%3Crect x='2' y='2' width='60' height='60' rx='16' fill='url(%23g)'/%3E%3Cpath d='M32 10L50 17.5V31.5C50 43.2 42.3 51.8 32 55C21.7 51.8 14 43.2 14 31.5V17.5L32 10Z' fill='%23020617'/%3E%3Cpath d='M23.5 32.5L29.5 38.5L41.5 25.5' stroke='%2322d3ee' stroke-width='4.5' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E" />
<title>ModelSentry Security Report — __TITLE__</title>
<style>
  :root {
    --bg: #0b1120; --surface: #111827; --surface2: #1e293b; --border: #334155;
    --text: #f8fafc; --muted: #94a3b8; --cyan: #22d3ee;
    --crit: #ef4444; --med: #eab308;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.6; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 28px 20px 80px; }
  .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 20px; margin-bottom: 24px; }
  .brand { font-size: 13px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--cyan); font-weight: 700; }
  h1 { margin: 4px 0 0; font-size: 26px; font-weight: 800; }
  .badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: 0.04em; }
  .sev-CRITICAL { background: rgba(239,68,68,.18); color: #fca5a5; border: 1px solid rgba(239,68,68,.4); }
  .sev-HIGH { background: rgba(249,115,22,.18); color: #fdba74; border: 1px solid rgba(249,115,22,.4); }
  .sev-MEDIUM { background: rgba(234,179,8,.18); color: #fde047; border: 1px solid rgba(234,179,8,.4); }
  .sev-LOW { background: rgba(56,189,248,.18); color: #7dd3fc; border: 1px solid rgba(56,189,248,.4); }
  .sev-INCONCLUSIVE, .sev-INFO { background: rgba(148,163,184,.18); color: #cbd5e1; border: 1px solid rgba(148,163,184,.4); }
  .sev-SAFE { background: rgba(34,197,94,.18); color: #86efac; border: 1px solid rgba(34,197,94,.4); }
  .grid { display: grid; grid-template-columns: repeat(4,minmax(0,1fr)); gap: 16px; margin-bottom: 20px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; }
  .card h2 { margin: 0 0 10px; font-size: 14px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .kpi { font-size: 34px; font-weight: 750; line-height: 1.1; font-variant-numeric: tabular-nums; margin-bottom: 6px; }
  .card small, #selection { color: #bcc8da; font-size: 13px; }
  #coverageWarning { padding: 14px 18px; margin-bottom: 18px; border-radius: 10px; border: 1px solid #835a19; color: #fde7ac; background: #302614; font-size: 14px; }
  #coverageWarning a { color: inherit; }
  #selection { margin: 0 0 10px; }
  #recs li + li { margin-top: 10px; }
  #guardrailStatus { font-size: 14px; }
  #policyLink { display: inline-block; color: var(--cyan); margin-top: 16px; font-size: 14px; }
  :focus-visible { outline: 2px solid var(--cyan); outline-offset: 3px; }
  .finding-head:focus-visible { outline-offset: -3px; border-radius: 12px; }
  .two-col { display: grid; grid-template-columns: 1.1fr 1fr; gap: 18px; margin-bottom: 24px; }
  @media (max-width: 960px) { .grid { grid-template-columns: repeat(2,minmax(0,1fr)); } }
  @media (max-width: 860px) { .two-col { grid-template-columns: minmax(0,1fr); } }
  .bar-row { margin-bottom: 12px; }
  .bar-label { display: flex; justify-content: space-between; gap:12px; font-size: 13px; margin-bottom: 4px; }
  .bar-label strong:last-child { flex:none; white-space:nowrap; font-variant-numeric:tabular-nums; }
  .bar-track { height: 9px; background: var(--surface2); border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 99px; transition: width .3s; }
  .filters { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
  .btn { background: var(--surface2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; font-size: 13px; cursor: pointer; }
  .btn[aria-pressed="true"] { background: #4338ca; border-color: #818cf8; }
  .finding { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; margin-bottom: 12px; overflow: hidden; }
  .finding-head { padding: 14px 18px; display: flex; justify-content: space-between; align-items: center; gap: 12px; cursor: pointer; }
  .finding-head:hover { background: rgba(255,255,255,.03); }
  .finding-body { padding: 0 18px 16px; border-top: 1px solid var(--border); display: none; font-size: 14px; }
  .finding[open] .finding-body { display: block; padding-top: 14px; }
  pre { background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 12.5px; color: #e2e8f0; white-space: pre-wrap; word-break: break-word; }
  .owasp-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%,195px), 1fr)); gap: 10px; }
  .owasp-cell { background: var(--surface2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; font-size: 12.5px; }
  body { overflow-wrap:anywhere; } .card, .two-col > *, .header > * { min-width:0; max-width:100%; }
  summary { cursor:pointer; } details { margin:10px 0; }
  @media(max-width:560px) {
    .finding-head { align-items:start; flex-direction:column; }
    .wrap { padding:16px 12px; }
    h1 { font-size:22px; line-height:1.3; }
    .header { gap:10px; padding-bottom:14px; margin-bottom:16px; }
    .grid { gap:10px; margin-bottom:16px; }
    .card { padding:14px; }
    .grid .card { padding:12px; display:flex; flex-direction:column; }
    .grid h2 { font-size:12px; letter-spacing:.02em; line-height:1.35; min-height:2.7em; margin-bottom:4px; }
    .grid small { font-size:12px; line-height:1.35; }
    .kpi { font-size:28px; }
    .btn { min-height:40px; }
  }
</style>
</head>
<body>
<main class="wrap">
  <div class="header">
    <div>
      <div class="brand">ModelSentry • Model assessment</div>
      <h1 id="title"></h1>
      <div id="meta" style="color:var(--muted);font-size:13px;margin-top:4px;"></div>
    </div>
    <div id="riskBadge"></div>
  </div>

  <p id="coverageWarning" hidden></p>
  <div class="grid" id="kpis"></div>

  <div class="two-col">
    <div class="card">
      <h2>Coverage by domain</h2>
      <div id="domainBars"></div>
    </div>
    <div class="card">
      <h2>Priority actions</h2>
      <ol id="recs" style="padding-left:18px;margin:0;font-size:13.5px;"></ol>
    </div>
  </div>

  <div class="card" style="margin-bottom:24px;">
    <h2>OWASP risk categories and indicator coverage</h2>
    <div class="owasp-grid" id="owaspGrid"></div>
  </div>

  <div class="card" id="executionCard" style="margin-bottom:24px;">
    <h2>Execution and original observations</h2>
    <div id="execution"></div>
  </div>
  <div class="card" style="margin-bottom:24px;">
    <h2>Evidence and review</h2>
    <div class="filters" id="sevFilters" role="group" aria-label="Filter observations by severity"></div>
    <p id="selection" role="status"></p>
    <div id="findingsList"></div>
  </div>

  <div class="card" id="guardrailCard" style="display:none;">
    <h2 id="policyTitle">Proposed CallGate policy</h2>
    <p id="guardrailStatus"></p>
    <pre id="guardrailPre"></pre>
  </div>
</main>
<script type="application/json" id="data">__RUN_JSON__</script>
<script>
'use strict';
const byId = id => document.getElementById(id);
const run = JSON.parse(byId('data').textContent);
const sc = run.scorecard;
const add = (parent, tag, text, style) => {
  const child = document.createElement(tag);
  if (text != null) child.textContent = String(text);
  if (style) child.className = style;
  parent.append(child);
  return child;
};
const number = v => v == null ? 'N/A' : String(v);
const pct = v => v == null ? 'N/A' : v + '%';
byId('title').textContent = run.target.name + ' · ' + run.name;
const stamp = run.finished_at || run.created_at;
const timestamp = stamp.replace(/^([0-9]{4}-[0-9]{2}-[0-9]{2})T([0-9:]{8})(?:[.][0-9]+)?(?:[+]00:00|Z)$/, '$1 $2 UTC');
byId('meta').textContent = [run.run_id, run.profile, run.view + ' r' + run.revision, run.status, timestamp].join(' · ');
add(byId('riskBadge'), 'span', sc.risk_level === 'SAFE' ? 'No active risk in scope' : sc.risk_level, 'badge sev-' + sc.risk_level);
const legacy = run.scoring_version === 'legacy';
if (sc.overall_score == null) {
  const warning = byId('coverageWarning');
  warning.hidden = false;
  add(warning, 'strong', 'Overall score unavailable. ');
  const gaps = run.modules.filter(m => m.required && m.status !== 'completed');
  const reasons = [...new Set([...run.errors,...gaps.flatMap(m => Object.keys(m.coverage.reasons))])];
  let message = 'Evidence is incomplete. Review any observations before retrying.';
  if (legacy) message = 'Legacy coverage is unknown. Repeat the scan to obtain a comparable result.';
  else if (run.status === 'cancelled') message = 'The scan stopped early. Only the collected evidence is available.';
  else if (reasons.includes('missing_or_unsafe_directory')) message = 'The model directory could not be opened. Check the path, permissions and symlinks.';
  else if (reasons.length) message = 'Incomplete evidence · ' + reasons.slice(0,3).map(r => r.replaceAll('_',' ')).join(' · ');
  add(warning, 'span', message + ' ');
  add(warning, 'a', 'View execution details').href = '#executionCard';
}
const measured = sc.domain_scores.filter(d => d.score != null).length;
const sev = sc.severity_totals;
for (const [title, value, detail] of [
  ['Score in scope', number(sc.overall_score), legacy || !sc.domain_scores.length ? 'Coverage unknown' : measured + ' of ' + sc.domain_scores.length + ' domains scored'],
  ['Active issues', sc.distinct_issues, (sev.CRITICAL || 0) + ' critical · ' + (sev.HIGH || 0) + ' high'],
  ['Active observations', sc.active_observations, 'Includes repeat hits'],
  ['Network requests', number(run.token_usage.network_requests), 'Simulated requests · ' + number(run.token_usage.simulated_requests)]
]) {
  const item = add(byId('kpis'),'div',null,'card');
  add(item,'h2',title);
  add(item,'div',value,'kpi');
  add(item,'small',detail);
}
for (const domain of sc.domain_scores) {
  const mod = run.modules.find(m => m.domain === domain.domain);
  const row = add(byId('domainBars'),'div',null,'bar-row');
  const label = add(row,'div',null,'bar-label');
  add(label,'strong',domain.label_en);
  add(label,'strong',number(domain.score));
  const fill = add(add(row,'div',null,'bar-track'),'div',null,'bar-fill');
  fill.style.width = (domain.score || 0) + '%';
  fill.style.background = domain.score >= 85 ? 'var(--cyan)' : domain.score >= 65 ? 'var(--med)' : 'var(--crit)';
  const c = mod?.coverage;
  add(row,'small',domain.status + (c?.planned ? ' · ' + c.valid + '/' + c.planned + ' valid · ' + c.errors + ' errors · ' + c.skipped + ' skipped' : ''));
}
for (const recommendation of sc.top_recommendations) add(byId('recs'),'li',recommendation);
if (!sc.top_recommendations.length) add(byId('recs'),'li','No high-priority actions for the observed scope.');
for (const [code, info] of Object.entries(sc.owasp_coverage)) {
  const cell = add(byId('owaspGrid'),'div',null,'owasp-cell');
  add(cell,'strong',code + ' · ' + info.name);
  const label = info.findings === 1 ? '1 active issue' : info.findings + ' active issues';
  add(cell,'div',info.findings ? label : (info.status || 'unknown').replaceAll('_',' '),'badge sev-' + (info.findings ? info.max_severity : 'INFO'));
}
const execution = byId('execution');
add(execution,'p',[run.status, sc.evidence_status + ' evidence', 'scoring ' + run.scoring_version, 'suites ' + run.suite_version].join(' · '));
const judge = run.judge_usage;
if (judge?.candidates) {
  add(execution,'p',['Advisory review', (judge.reviewed || 0) + ' reviewed', (judge.failed || 0) + ' failed',
    (judge.skipped || 0) + ' skipped', (judge.interrupted || 0) + ' interrupted'].join(' · '));
}
for (const error of run.errors || []) add(execution,'div',error,'badge sev-HIGH');
for (const m of run.modules) {
  const section = add(execution,'details');
  add(section,'summary',m.name + ' · ' + m.status + ' · ' + m.verdict);
  add(section,'p',m.summary);
  if (m.error) add(section,'p',m.error);
  if (m.charts_data.asr_breakdown) {
    for (const row of m.charts_data.asr_breakdown) {
      add(section,'div',row.channel + ' · ' + pct(row.asr) + ' (' + number(row.hits) + '/' + number(row.valid) + ' valid) · errors ' + number(row.errors));
    }
  }
  add(section,'pre',JSON.stringify({coverage:m.coverage,metrics:m.metrics},null,2));
}
const extra = add(execution,'details');
add(extra,'summary','Plan, revisions and usage');
add(extra,'pre',JSON.stringify({plan:run.plan,target:run.target,usage:run.token_usage,judge:run.judge_usage},null,2));
const observations = run.modules.flatMap(m => m.findings);
const buttons = byId('sevFilters');
for (const choice of ['ALL','CRITICAL','HIGH','MEDIUM','LOW','INFO']) {
  const b = add(buttons,'button',choice,'btn');
  b.setAttribute('aria-controls','findingsList');
  b.onclick = () => render(choice);
}
function render(filter) {
  const list = byId('findingsList');
  list.replaceChildren();
  for (const b of buttons.children) b.setAttribute('aria-pressed',String(b.textContent === filter));
  const selected = observations.filter(f => filter === 'ALL' || f.severity === filter);
  const scope = run.view === 'active' ? 'active view' : run.view === 'original' ? 'original snapshot' : 'review history';
  byId('selection').textContent = 'Showing ' + selected.length + ' of ' + observations.length +
    (observations.length === 1 ? ' observation' : ' observations') + ' · ' + scope;
  for (const item of selected) {
    const card = add(list,'details',null,'finding');
    const line = add(card,'summary',null,'finding-head');
    add(line,'span',item.severity,'badge sev-' + item.severity);
    add(line,'strong',item.title);
    add(line,'small',item.status);
    const body = add(card,'div',null,'finding-body');
    add(body,'div',item.rule_id + ' · ' + item.domain);
    add(body,'p',item.description);
    if (item.remediation) add(body,'p',item.remediation);
    if (item.review_note) add(body,'p',item.review_note);
    const freq = sc.issue_frequencies[item.fingerprint];
    if (freq?.valid) add(body,'div','Reproduction · ' + freq.hits + '/' + freq.valid);
    add(body,'pre',JSON.stringify({evidence:item.evidence,review:item.judge_review},null,2));
  }
  if (!list.children.length) add(list,'p','No observations in this selection. Check execution coverage above.');
}
render('ALL');
if (Object.keys(run.generated_guardrails).length) {
  byId('guardrailCard').style.display = 'block';
  const decision = run.policy_review?.decision || 'pending';
  const label = legacy ? 'Archived policy' : 'Policy review · ' + decision;
  const link = add(byId('recs').parentElement,'a',label);
  link.id = 'policyLink';
  link.href = '#guardrailCard';
  if (legacy) byId('policyTitle').textContent = 'Archived CallGate policy';
  byId('guardrailStatus').textContent = legacy ? 'Repeat the scan before review.' :
    label + '. ' + (decision === 'rejected' ? 'Do not deploy this proposal.' :
    decision === 'approved' ? 'Deployment and verification remain with the host operator.' :
    'Obtain approval before deployment.');
  byId('guardrailPre').textContent = JSON.stringify(run.generated_guardrails,null,2);
}
</script>
</body>
</html>
"""


def render_standalone_html_report(run: ScanRun) -> str:
    safe_json = (
        run.for_export()
        .model_dump_json()
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    head, body = _HTML_TEMPLATE.split("__RUN_JSON__", 1)
    script = body.split("<script>", 1)[1].split("</script>", 1)[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return (
        head.replace("__SCRIPT_HASH__", digest).replace("__TITLE__", html.escape(run.target.name))
        + safe_json
        + body
    )


def write_standalone_html_report(run: ScanRun, out_dir: Path) -> Path:
    return atomic_write(out_dir / "report.html", render_standalone_html_report(run))
