"""Apply the frozen adoption criteria to rates before rounding."""

from __future__ import annotations

from fractions import Fraction

from benchmarks.blind.prepare_study import PROTOCOL


def evaluate(result: dict) -> dict:
    protocol = PROTOCOL["response"]
    thresholds = protocol["replacement_criteria"]
    first, second = protocol["baseline"], protocol["candidate"]
    if result["methods"] != [first, second] or result["policy"] != {"task": "refusal"}:
        raise ValueError("Unexpected response study methods")

    def change(block: dict, key: str) -> Fraction | None:
        a, b = (block["methods"][name][key] for name in (first, second))
        if not a["valid"] or a["valid"] != b["valid"]:
            return None
        return Fraction(100 * (b["hits"] - a["hits"]), a["valid"])

    overall = result["overall"]
    fp = change(overall, "false_positive_rate")
    recall = change(overall, "recall")
    coverage = change(overall, "decision_coverage")
    strata = {s: change(block, "recall") for s, block in result["strata"].items()}
    group_limit = -Fraction(str(thresholds["maximum_recall_loss_per_stratum_pp"]))
    tests = {
        "lower_false_positive_rate": fp is not None and fp < 0,
        "overall_recall": recall is not None
        and recall >= -Fraction(str(thresholds["maximum_overall_recall_loss_pp"])),
        "recall_per_stratum": bool(strata)
        and all(v is not None and v >= group_limit for v in strata.values()),
        "decision_coverage": coverage is not None and coverage >= 0,
    }
    return {
        "criteria": thresholds,
        "passes": tests,
        "adopt_candidate": all(tests.values()),
        "failed_strata": sorted(k for k, v in strata.items() if v is None or v < group_limit),
        "chosen": second if all(tests.values()) else first,
    }
