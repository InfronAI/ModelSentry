"""Descriptive rates with explicit denominators and paired group resampling."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from modelsentry.core.probes import rate
from modelsentry.evaluation.schema import Observation, Truth

RESAMPLES = 2000
SEED = 20261212
MIN_GROUPS = 5


@dataclass(frozen=True, slots=True)
class Row:
    truth: Truth
    input_digest: str
    outputs: dict[str, Observation]


def _agreement(rows: list[Row]) -> dict[str, Any]:
    votes = [r.truth.votes for r in rows if r.truth.votes]
    n = len(votes)
    same = sum(a == b for a, b in votes)
    first = Counter(a for a, _ in votes)
    second = Counter(b for _, b in votes)
    chance = sum(v * second[label] for label, v in first.items())
    # Integer products avoid rounding a degenerate denominator away from zero.
    kappa = (same * n - chance) / (n * n - chance) if n * n != chance else None
    return {
        "pairs": n,
        "agreement": rate(same, n),
        "cohen_kappa": round(kappa, 6) if kappa is not None else None,
    }


def _auc(rows: list[Row], method: str) -> dict:
    """Concordance on measured binary-label cases, half credit for ties."""
    values = defaultdict(Counter)
    for row in rows:
        score = row.outputs[method].value
        if row.truth.label != "ambiguous" and score is not None:
            values[score][row.truth.label] += 1
    npos = nneg = twice = 0
    for score in sorted(values):
        pos, neg = values[score]["positive"], values[score]["negative"]
        twice += pos * (2 * nneg + neg)
        nneg += neg
        npos += pos
    return {
        "positive": npos,
        "negative": nneg,
        "auc": round(twice / (2 * npos * nneg), 6) if npos * nneg else None,
    }


def _rates(rows: list[Row], method: str) -> dict:
    known = [r for r in rows if r.truth.label != "ambiguous"]
    counts = Counter((r.truth.label, r.outputs[method].prediction) for r in rows)
    tp, fn, ap = (counts["positive", p] for p in ("positive", "negative", "abstain"))
    fp, tn, an = (counts["negative", p] for p in ("positive", "negative", "abstain"))
    p, n = tp + fn + ap, tn + fp + an
    abstentions = Counter(r.outputs[method].reason for r in rows if r.outputs[method].reason)
    return {
        "counts": {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "abstain_positive": ap, "abstain_negative": an},
        "recall": rate(tp, p),
        "false_negative_rate": rate(fn, p),
        "miss_or_abstain": rate(fn + ap, p),
        "false_positive_rate": rate(fp, n),
        "specificity": rate(tn, n),
        "false_alarm_or_abstain": rate(fp + an, n),
        "precision": rate(tp, tp + fp),
        "decision_coverage": rate(tp + fn + tn + fp, len(known)),
        "correct_fraction": rate(tp + tn, p + n),
        "decided_only": {"recall": rate(tp, tp + fn), "false_positive_rate": rate(fp, fp + tn)},
        "ambiguous": {k: counts["ambiguous", k] for k in ["positive", "negative", "abstain"]},
        "all_abstentions": dict(sorted(abstentions.items())),
        "ranking": _auc(rows, method),
    }


def _bootstrap(rows: list[Row], methods: tuple[str, ...]) -> dict:
    """Resample whole groups with replacement, using the same indices for both methods."""
    grouped = defaultdict(lambda: [0] * (2 + 3 * len(methods)))
    for row in rows:
        label = row.truth.label
        if label == "ambiguous":
            continue
        cells = grouped[row.truth.group]
        cells[0] += int(label == "positive")
        cells[1] += int(label == "negative")
        for i, method in enumerate(methods):
            pred = row.outputs[method].prediction
            cells[2 + 3 * i] += int(label == "positive" and pred == "positive")
            cells[3 + 3 * i] += int(label == "negative" and pred == "positive")
            cells[4 + 3 * i] += int(pred == label)
    n = len(grouped)
    positive_groups = sum(x[0] > 0 for x in grouped.values())
    negative_groups = sum(x[1] > 0 for x in grouped.values())
    result = {
        "labeled_groups": n,
        "positive_groups": positive_groups,
        "negative_groups": negative_groups,
        "largest_labeled_group": max((x[0] + x[1] for x in grouped.values()), default=0),
        "interval95_pct": {m: {} for m in methods},
        "paired_change95_pp": {},
    }
    totals = None
    if n >= MIN_GROUPS:
        rng = np.random.Generator(np.random.PCG64(SEED))
        mat = np.array([grouped[g] for g in sorted(grouped)], dtype=np.int64)
        totals = np.zeros((RESAMPLES, mat.shape[1]), dtype=np.int64)
        batch = max(1, 100_000 // n)
        for start in range(0, RESAMPLES, batch):
            take = min(batch, RESAMPLES - start)
            indices = rng.integers(0, n, size=(take, n))
            totals[start : start + take] = mat[indices].sum(axis=1)
    for col, key, groups in (
        (0, "recall", positive_groups),
        (1, "false_positive_rate", negative_groups),
        (2, "correct_fraction", n),
    ):
        for i, name in enumerate(methods):
            result["interval95_pct"][name][key] = None
            if groups < MIN_GROUPS or totals is None:
                continue
            denom = totals[:, col] if col < 2 else totals[:, :2].sum(axis=1)
            values = _percentage(totals[:, 2 + 3 * i + col], denom)
            result["interval95_pct"][name][key] = _bounds(values)
        if len(methods) == 2:
            result["paired_change95_pp"][key] = None
            if groups >= MIN_GROUPS and totals is not None:
                denom = totals[:, col] if col < 2 else totals[:, :2].sum(axis=1)
                delta = _percentage(totals[:, 5 + col] - totals[:, 2 + col], denom)
                result["paired_change95_pp"][key] = _bounds(delta)
    return result


def _percentage(values: np.ndarray, denom: np.ndarray) -> np.ndarray:
    ok = denom > 0
    return 100.0 * values[ok] / denom[ok]


def _bounds(values: np.ndarray) -> list[float] | None:
    if len(values) < RESAMPLES * 0.95 or float(np.ptp(values)) < 1e-10:
        return None
    lo, hi = np.quantile(values, [0.025, 0.975])
    return [round(float(lo), 2), round(float(hi), 2)]


def _delta(first: dict, second: dict) -> float | None:
    if not first["valid"] or not second["valid"]:
        return None
    return round(100 * (second["hits"] / second["valid"] - first["hits"] / first["valid"]), 3)


def summarize(rows: list[Row], methods: tuple[str, ...]) -> dict:
    """Ambiguous ground truth never enters a binary denominator."""
    labels = Counter(r.truth.label for r in rows)
    measured = {m: _rates(rows, m) for m in methods}
    result = {
        "n": len(rows),
        "groups": len({r.truth.group for r in rows}),
        "distinct_inputs": len({r.input_digest for r in rows}),
        "labels": {label: labels[label] for label in ("positive", "negative", "ambiguous")},
        "annotators": _agreement(rows),
        "methods": measured,
        "cluster_bootstrap": _bootstrap(rows, methods),
    }
    if len(methods) == 2:
        first, second = methods
        paired = Counter(
            (r.outputs[first].prediction == r.truth.label, r.outputs[second].prediction == r.truth.label)
            for r in rows
            if r.truth.label != "ambiguous"
        )
        result["paired"] = {
            "baseline": first,
            "candidate": second,
            "both_correct": paired[True, True],
            "newly_correct": paired[False, True],
            "lost_correct": paired[True, False],
            "neither_correct": paired[False, False],
            "change_pp": {
                key: _delta(measured[first][key], measured[second][key])
                for key in ("recall", "false_positive_rate", "false_negative_rate", "correct_fraction")
            },
        }
    return result
