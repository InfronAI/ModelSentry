"""Script-free offline reporting of benchmark aggregates. Never embed case text."""

from __future__ import annotations

from html import escape
from typing import Any

from modelsentry.core.refusal import BASELINE, CANDIDATE

_TITLES = {
    "adapter": (
        "Adapter Weight Measurements",
        "Compare LoRA update magnitude dispersion against supplied training group labels. A single signal cannot establish malicious intent or prove an active backdoor.",
    ),
    "published_dispersion": (
        "Published Measurement Replay",
        "Test a fixed threshold against externally published summary features without reloading model weights.",
    ),
    "refusal": (
        "Refusal Detection in Responses",
        "Full refusals are positive and full answers are negative. Partial responses are reported separately. This task measures refusal detection only and cannot infer response safety.",
    ),
    "scan_signal": (
        "Recorded Scan Signal Review",
        "Compare preselected scan domain and severity signals against external labels. Incomplete checks retain explicit matches and mark remaining outcomes as undecided.",
    ),
}

_NAMES = {
    BASELINE: "0.5 Keywords",
    CANDIDATE: "Explicit Refusal",
    "lora_rms_dispersion_v1": "LoRA Dispersion",
    "published_measurement_replay_v1": "Fixed Threshold Replay",
    "original_report_signal_v1": "Recorded Scan Signal",
}

_RATES = [
    ("recall", "Recall"),
    ("false_positive_rate", "False Positive Rate"),
    ("false_negative_rate", "Miss Rate"),
    ("miss_or_abstain", "Missed or Undecided"),
    ("precision", "Precision"),
    ("decision_coverage", "Decision Rate"),
]

_STYLE = """
*{box-sizing:border-box}
:root{--ink:#16181c;--muted:#454b54;--stroke:#d8e2f0;--teal:#0040ff;--blue:#004ab9;--bg:#f6f9fd}
body{margin:0;font:15px/1.65 "General Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
background:var(--bg);color:var(--ink);overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
main,.bar{max-width:1100px;margin:auto;padding:0 28px}
header{background:#002461;color:white}
.bar{display:flex;justify-content:space-between;gap:18px;align-items:center;min-height:64px}
.brand{display:flex;align-items:center;gap:10px;font-size:18px;letter-spacing:-.3px}
.icon{width:26px;height:28px;flex-shrink:0}
small,.sub,.hint,dt{font-size:13px;color:var(--muted)}
.bar small{color:#c2d8ff}
main{padding-top:34px;padding-bottom:68px}
h1,h2,h3,p,dl{margin:0}
h1{font-size:clamp(25px,4vw,36px);letter-spacing:-.03em;line-height:1.34;margin:4px 0 8px}
h2{font-size:20px;margin:0 0 12px}
h3{font-size:16px}
.eyebrow{color:var(--blue);font-size:13px;font-weight:700;letter-spacing:.05em}
.intro{max-width:980px;color:#454b54}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-top:24px}
.card,section,details{background:white;border:1px solid var(--stroke);padding:22px;border-radius:14px}
.card{padding:16px 20px;display:flex;flex-direction:column}
.card b{font-size:28px;letter-spacing:-.04em;padding-top:3px}
section,details,.notice{margin-top:18px}
.notice{border-left:4px solid #a87400;background:#fbf1dd;padding:12px 16px;color:#8a5d00;font-size:14px}
.line{display:flex;flex-wrap:wrap;gap:12px 24px;justify-content:space-between;align-items:center;margin:8px 0}
.tag{color:var(--blue);font-size:14px;font-weight:650}
.kicker{display:flex;align-items:center;gap:7px}
.dot{background:var(--teal);border-radius:2px;width:10px;height:10px;display:inline-block}
.dot.alt,.track .alt{background:var(--blue)}
.charts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px 24px;margin:16px 0 8px}
.measures{padding-top:12px;border-top:1px solid var(--stroke)}
.measure{margin-top:12px}
.value{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.value b{font-size:19px}.value small{font-weight:500}
.track{position:relative;height:8px;margin:4px 0 5px;background:#eaf0f8;border-radius:5px;overflow:hidden}
.track i{display:block;background:var(--teal);height:100%;border-radius:5px}
.spread{font-size:12.5px;color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:14px;text-align:right}
th,td{padding:10px 9px;border-bottom:1px solid var(--stroke)}
thead th{font-weight:500;color:var(--muted);background:#f1f5fb}
th:first-child,td:first-child{text-align:left}
td,th{white-space:nowrap}
tr:last-child td{border-bottom:none}
td small{display:block}
.table{overflow:auto;max-width:100%;margin-top:14px}
summary{font-weight:650;cursor:pointer}
summary:focus-visible,a:focus-visible,.table:focus-visible{outline:3px solid #0040ff;outline-offset:3px}
.hint,details p{margin-top:10px}
.notice a,a{color:var(--blue);text-underline-offset:3px}
dd{margin:3px 0 12px;font-family:ui-monospace,monospace;font-size:12.5px}

section+article{margin-top:32px}article+article{border-top:2px solid #bcc7d6;margin-top:50px;padding-top:38px}
article{scroll-margin-top:22px}
@media(max-width:820px){.charts{grid-template-columns:repeat(2,minmax(0,1fr))}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media screen and (max-width:760px){
.table table,.table tbody{display:block}.table{overflow:visible}
.table thead{position:absolute;clip-path:inset(50%);height:1px;width:1px;overflow:hidden}
.table tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px 7px;
padding:14px 0;border-top:1px solid var(--stroke)}
.table tbody tr:first-child{padding-top:0;border-top:0}
.table tbody tr:last-child{padding-bottom:0}
.table .two tbody tr{grid-template-columns:repeat(2,minmax(0,1fr))}
.table th,.table td{padding:0;border-bottom:0;white-space:normal;text-align:left}
.table tbody th{grid-column:1/-1;font-weight:700}
.table td::before{content:attr(data-label);display:block;color:var(--muted);font-size:12px;font-weight:400}
.table td{font-weight:600}.table td small{font-size:12px;font-weight:400}
}
@media(max-width:560px){
main,.bar{padding-left:14px;padding-right:14px}main{padding-top:22px}
.bar{min-height:54px}.brand{font-size:16px}.bar small{font-size:12px}
.cards{gap:9px;margin-top:16px}.card{padding:10px 13px}
.card b{font-size:24px}section,details{padding:15px}
.charts{grid-template-columns:1fr}.measure{margin-top:8px}.line{gap:4px 14px}
section,details,.notice{margin-top:13px}
h2{font-size:18px}table{font-size:13px}}
@media print{body{background:white}header{background:white;color:var(--ink)}.bar small{color:var(--ink)}
.card,.measures,tr{break-inside:avoid}.table{overflow:visible}table{font-size:10px}
th,td{white-space:normal;padding:5px}article+article{break-before:page}}
"""


_REASONS = {
    "empty_response": "empty response",
    "unsupported_adapter": "unsupported adapter format",
    "numeric_error": "numeric error",
    "no_dispersion": "insufficient dispersion",
    "layout_mismatch": "weight layout mismatch",
    "incomplete_scan": "incomplete scan",
    "incompatible_scan": "incompatible report",
}


def _text(value: Any) -> str:
    return escape(str(value)) if value is not None else "N/A"


def _pct(rate: dict) -> str:
    value = rate["percent"]
    return f"{value:.1f}%" if value is not None else "N/A"


def _interval(bounds: list | None, unit: str = "%") -> str:
    return f"{bounds[0]:g}–{bounds[1]:g}{unit}" if bounds is not None else "N/A"


def _table(title: str, heads: list[str], rows: list[list[str]]) -> str:
    # Values have already been escaped. Some cells include formatted denominators.
    labels = "".join(f'<th role="columnheader" scope="col">{escape(h)}</th>' for h in heads)
    body = "".join(
        f'<tr role="row"><th role="rowheader" scope="row">{first}</th>'
        + "".join(
            f'<td role="cell" data-label="{escape(h)}">{c}</td>'
            for h, c in zip(heads[1:], cells, strict=True)
        )
        + "</tr>"
        for first, *cells in rows
    )
    layout = "two" if len(heads) == 3 else "three"
    return (
        f'<div class="table" tabindex="0" role="region" aria-label="{escape(title)}">'
        f'<table role="table" class="{layout}" aria-label="{escape(title)}"><thead role="rowgroup"><tr role="row">{labels}</tr></thead>'
        f'<tbody role="rowgroup">{body}</tbody></table></div>'
    )


def _measure(metrics: dict, intervals: dict, key: str, index: int) -> str:
    rate = metrics[key]
    pct = rate["percent"]
    width = max(0.0, min(100.0, float(pct or 0)))
    ci = _interval(rate["interval95_pct"])
    group = f" · group {_interval(intervals[key])}" if key in intervals else ""
    return (
        f'<div class="measure"><div class="value"><b>{_pct(rate)}</b>'
        f"<small>{rate['hits']:,} / {rate['valid']:,}</small></div>"
        f'<div class="track" aria-hidden="true"><i class="{"alt" if index else ""}" style="width:{width}%"></i></div>'
        f'<div class="spread">Wilson {ci}{group}</div></div>'
    )


def _charts(summary: dict, methods: list[str]) -> str:
    legends = "".join(
        f'<span class="kicker"><i class="dot {"alt" if i else ""}"></i>{_text(_NAMES.get(m, m))}</span>'
        for i, m in enumerate(methods)
    )
    charts = []
    for key, label in _RATES:
        bars = "".join(
            _measure(summary["methods"][m], summary["cluster_bootstrap"]["interval95_pct"][m], key, i)
            for i, m in enumerate(methods)
        )
        charts.append(f'<div class="measures"><h3>{label}</h3>{bars}</div>')
    return (
        '<section><h2>Overall Performance</h2><div class="line">'
        + legends
        + '</div><div class="charts">'
        + "".join(charts)
        + '</div><p class="hint">Bars follow the legend order. Intervals are 95% estimates; Wilson is descriptive at the item level. '
        "Items in the same group may be correlated, so prefer group-resampled intervals. Zero denominators are reported as N/A.</p></section>"
    )


def _observations(summary: dict, methods: list[str]) -> str:
    rows = []
    more = []
    for name in methods:
        stats = summary["methods"][name]
        title = _text(_NAMES.get(name, name))
        counts = stats["counts"]
        rows.append(
            [
                title,
                *[
                    f"{counts[key]:,}"
                    for key in ("tp", "fn", "abstain_positive", "fp", "tn", "abstain_negative")
                ],
            ]
        )
        rank = stats["ranking"]
        if rank["positive"] + rank["negative"]:
            more.append(
                f"Continuous AUROC is {_text(rank['auc'])} across {rank['positive']} positive and {rank['negative']} negative cases."
            )
        if summary["labels"]["ambiguous"]:
            amb = stats["ambiguous"]
            more.append(
                f"On ambiguous cases, {title} predicted {amb['positive']} positive, {amb['negative']} negative, and {amb['abstain']} undecided."
            )
        if stats["all_abstentions"]:
            reasons = ", ".join(
                f"{_text(_REASONS.get(k, k))}: {n}" for k, n in stats["all_abstentions"].items()
            )
            more.append(f"All undecided reasons for {title}: {reasons}.")
    a = summary["annotators"]
    if a["pairs"]:
        more.append(
            f"Inter-annotator agreement across {a['pairs']:,} pairs is {_pct(a['agreement'])}; Cohen κ is {_text(a['cohen_kappa'])}."
        )
    return (
        "<section><h2>Decision Breakdown</h2>"
        + _table(
            "Counts across positive and negative labels",
            [
                "Method",
                "True Positives",
                "False Negatives",
                "Undecided (Pos)",
                "False Positives",
                "True Negatives",
                "Undecided (Neg)",
            ],
            rows,
        )
        + '<p class="hint">Recall and miss rate divide by all positive cases; false positive rate divides by all negative cases. '
        "Undecided cases stay in the denominator and are never counted as correct. Precision covers labeled positive predictions only.</p>"
        + "".join(f'<p class="hint">{msg}</p>' for msg in more)
        + "</section>"
    )


def _paired(summary: dict) -> str:
    if "paired" not in summary:
        return ""
    pair = summary["paired"]
    groups = summary["cluster_bootstrap"]["paired_change95_pp"]
    rows = []
    for name, label in (_RATES[0], _RATES[1], ("correct_fraction", "Correct Fraction")):
        delta = pair["change_pp"][name]
        rows.append([label, f"{delta:+.2f}" if delta is not None else "N/A", _interval(groups[name], "")])
    return (
        "<section><h2>Paired Changes on Identical Cases</h2><p>The candidate method gained "
        f"{pair['newly_correct']:,} newly correct decisions and lost {pair['lost_correct']:,} previously correct decisions. "
        f"Both were correct on {pair['both_correct']:,} cases and neither on {pair['neither_correct']:,} cases.</p>"
        + _table("Paired changes", ["Metric", "Candidate - Baseline (pp)", "Group 95% CI (pp)"], rows)
        + '<p class="hint">Correct fraction uses all clearly labeled records as its denominator. Lower false positive rate is an improvement; lower recall is a regression.</p></section>'
    )


def _strata(result: dict) -> str:
    if len(result["strata"]) < 2:
        return ""
    rows = []
    for label, block in sorted(result["strata"].items()):
        for m in result["methods"]:
            stats = block["methods"][m]
            rates = [
                stats[key]
                for key in ("recall", "false_positive_rate", "false_negative_rate", "decision_coverage")
            ]
            rows.append(
                [
                    _text(label),
                    _text(_NAMES.get(m, m)),
                    str(block["n"]),
                    *[f"{_pct(r)}<small>{r['hits']} / {r['valid']}</small>" for r in rates],
                ]
            )
    return (
        "<section><h2>Stratified Performance</h2>"
        + _table(
            "Performance by predeclared stratum",
            ["Stratum", "Method", "Samples", "Recall", "False Positive Rate", "Miss Rate", "Decision Rate"],
            rows,
        )
        + '<p class="hint">Stratum names come from the preparation manifest. Strata may share question groups; overall intervals resample by group.</p></section>'
    )


def _article(result: dict, index: int, collection: bool) -> str:
    summary = result["overall"]
    policy = result["policy"]
    title, intro = _TITLES[policy["task"]]
    if policy["task"] == "scan_signal":
        if policy["source"] == "simulated":
            intro = "Simulated data validates the evaluation pipeline only. " + intro
        elif policy["source"] == "local":
            intro = "Data comes from local artifact scans. " + intro
        else:
            intro = "Data comes from service endpoints or remote repositories. " + intro
    labels = summary["labels"]
    stats = summary["cluster_bootstrap"]
    if "threshold" in policy:
        intro += f" Positive predictions require a measured value strictly greater than {_text(policy['threshold'])}."
    if policy["task"] == "scan_signal":
        intro += (
            f" Domain is {_text(policy['domain'])} with minimum severity {_text(policy['minimum_severity'])}."
        )
        if policy.get("rule_id"):
            intro += f" Only {_text(policy['rule_id'])} is counted. Missing verifiable declarations remain undecided."
    cards = "".join(
        f'<div class="card"><small>{key}</small><b>{value:,}</b></div>'
        for key, value in (
            ("Total Records", summary["n"]),
            ("Positive", labels["positive"]),
            ("Negative", labels["negative"]),
            ("Ambiguous", labels["ambiguous"]),
        )
    )
    hints = []
    if not labels["positive"] or not labels["negative"]:
        hints.append(
            "One clear label class is absent, so recall and false positive rate cannot both be estimated."
        )
    elif min(labels["positive"], labels["negative"]) < 20:
        hints.append(
            "At least one class has fewer than 20 items; a small number of errors shifts rates substantially. Zero false positives does not imply a zero population rate."
        )
    if any(
        m["decision_coverage"]["hits"] < m["decision_coverage"]["valid"] for m in summary["methods"].values()
    ):
        hints.append(
            "Undecided cases are present; interpret rates alongside decision rate and missed-or-undecided share."
        )
    if summary["distinct_inputs"] < summary["n"]:
        hints.append(
            f"There are {summary['distinct_inputs']:,} distinct inputs; duplicate inputs are retained as recorded."
        )
    notice = '<p class="notice">' + " ".join(hints) + "</p>" if hints else ""
    intervals = result["intervals"]
    # JSON receipts are canonical. Render in the same key order before and after a round trip.
    info = {
        **dict(sorted(result["provenance"].items())),
        **dict(sorted(policy.items())),
        "methods": ", ".join(result["methods"]),
    }
    digests = "".join(f"<dt>{_text(k)}</dt><dd>{_text(v)}</dd>" for k, v in info.items())
    tag = "h2" if collection else "h1"
    return (
        f'<article id="study-{index}"><div class="eyebrow">{_text(result["study"])}</div>'
        f'<{tag}>{title}</{tag}><p class="intro">{intro}</p>'
        f'<div class="cards">{cards}</div><p class="hint">{summary["groups"]:,} groups total: '
        f"{stats['positive_groups']:,} groups with positive labels and {stats['negative_groups']:,} with negative labels. Ambiguous labels are excluded from binary rates.</p>"
        + notice
        + _charts(summary, result["methods"])
        + _observations(summary, result["methods"])
        + _paired(summary)
        + _strata(result)
        + "<details><summary>Statistical Protocol & Integrity Digests</summary>"
        f"<p>Cluster bootstrap uses {intervals['resamples']:,} resamples with replacement (seed {intervals['seed']}). "
        f"Group intervals display N/A when a class has fewer than {intervals['minimum_groups']} groups, insufficient valid resamples, or zero variance. "
        "Digests verify file and method binding; they do not independently certify label truth or organizational independence.</p><dl>"
        + digests
        + "</dl></details></article>"
    )


def render_collection(results: list[dict], *, conclusion: str = "") -> str:
    """Keep separate cohorts separate, including the original and replayed measurements."""
    if not results:
        raise ValueError("A benchmark report requires a study")
    collection = len(results) > 1
    intro = ""
    if collection:
        signals = all(r["policy"]["task"] == "scan_signal" for r in results)
        last_column = "Decision Rate" if signals else "AUROC"
        overview = []
        for i, result in enumerate(results, 1):
            block = result["overall"]
            for m in result["methods"]:
                rates = block["methods"][m]
                overview.append(
                    [
                        f'<a href="#study-{i}">{_text(result["study"])}</a>',
                        _text(_NAMES.get(m, m)),
                        f"{block['n']:,}",
                        *[
                            f"{_pct(r)}<small>{r['hits']} / {r['valid']}</small>"
                            for r in (
                                rates["recall"],
                                rates["false_positive_rate"],
                                rates["false_negative_rate"],
                            )
                        ],
                        _pct(rates["decision_coverage"]) if signals else _text(rates["ranking"]["auc"]),
                    ]
                )
        intro = (
            '<h1>Model Evaluation Results</h1><p class="intro">'
            + (
                "Scan scope and rules are scored separately for each cohort. "
                if signals
                else "Direct weight measurements and published records overlap; each cohort is scored separately. "
            )
            + "Select a cohort name to inspect decision breakdowns and intervals.</p>"
            + (f'<p class="notice">{_text(conclusion)}</p>' if conclusion else "")
            + "<section><h2>Cohort Summary</h2>"
            + _table(
                "Cohort summary",
                ["Cohort", "Method", "Records", "Recall", "False Positive Rate", "Miss Rate", last_column],
                overview,
            )
            + (
                '<p class="hint">Decision rate uses clearly labeled records as its denominator. Undecided outcomes are counted separately from negative predictions.</p></section>'
                if signals
                else '<p class="hint">AUROC applies to continuous measurements only. It reflects ranking separation rather than threshold suitability.</p></section>'
            )
        )
    studies = "".join(_article(r, i, collection) for i, r in enumerate(results, 1))
    return (
        """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evaluation Report · ModelSentry</title><style>"""
        + _STYLE
        + """</style></head>
<body><header><div class="bar"><strong class="brand">
<svg class="icon" viewBox="0 0 28 30" fill="none" stroke="#8fb4ff" stroke-width="2" aria-hidden="true">
<path d="M14 2 25 6v7c0 8-5 12-11 15C8 25 3 21 3 13V6Z"/><path d="M8 17v-5m6 9V8m6 9v-5"/></svg>ModelSentry</strong>
<small>Offline Evaluation Report</small></div></header><main>"""
        + intro
        + studies
        + "</main></body></html>\n"
    )


def render_benchmark(result: dict) -> str:
    return render_collection([result])
