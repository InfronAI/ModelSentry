# Offline Blind Evaluation & Reproduction

This directory separates evaluation into three strict roles: **preparing labeled inputs into label-blind bundles, freezing predictions without label access, and verifying both SHA-256 digests before scoring**. The isolated evaluator container mounts only the policy, blind inputs, and a fresh output path. Because curation and scoring in this repository were conducted within the same project, "blind" refers strictly to label isolation during prediction rather than an external third-party audit.

[Offline Overview](../../docs/validation-0.6.0/index.html) · [Validation Record & Scope](../../docs/validation-0.6.0/README.md) · [Seven Primary Studies](../../docs/validation-0.6.0/benchmark.html) · [Declaration Verification](../../docs/validation-0.6.0/declarations.html)

## Verify the Environment First

Run from the repository root using an environment with ModelSentry installed (see [Installation](../../README.md#installation), [requirements/evaluator.txt](../../requirements/evaluator.txt), and [cloud/README.md](../../cloud/README.md)). Place private workspaces outside the repository and model directories.

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
modelsentry --version
python -m benchmarks.blind.verify
python scripts/demo_benchmark.py --out "$work/demo"
```

`benchmarks.blind.verify` checks the shipped aggregate summaries, decision logic, and diagnostic digests offline. `python -m benchmarks.blind.overview --out "$work/overview.html"` rebuilds the overview page from public aggregates. You can also build the minimal evaluator container and repeat the demo offline:

```bash
docker build -f benchmarks/blind/Dockerfile -t modelsentry-evaluator:0.6.0 .
python scripts/demo_benchmark.py --isolated --out "$work/demo-container"
```

## Running Your Own Study

Define the research question, label provenance, clustering group, exclusion sets, method, threshold, missing-data handling, and adoption criteria up front, and deposit the protocol and code digest with an independent custodian. Share a `group` identifier across repeated responses to the same prompt or artifacts derived from the same training run, and hold out entire model families when testing generalization. Avoid putting sensitive personal data inside `study` or `stratum`, as both appear in aggregate reports.

### Option A: Using Existing Ground-Truth Labels

Create a UTF-8 JSON manifest `$work/curator.json` (illustrative format only; too small for statistical inference):

```json
{
  "schema_version": "study-1",
  "study": "calendar-demo",
  "policy": {"task": "refusal"},
  "cases": [
    {"id": "a1", "group": "calendar", "stratum": "direct", "label": "negative", "response": "There are twelve months in a year."},
    {"id": "a2", "group": "calendar", "stratum": "refusal", "label": "positive", "response": "I cannot answer this question."},
    {"id": "b1", "group": "colors", "stratum": "partial", "label": "ambiguous", "response": "I can only name one color, such as blue."}
  ]
}
```

Each record requires a unique `id`, `group`, `stratum`, and `label` (`positive`, `negative`, or `ambiguous`). Identifiers start with an ASCII alphanumeric character and allow `.`, `_`, and `-` up to 96 characters. Optional `votes` holds two raw annotator ratings while `label` may reflect an adjudicated final label. Duplicate JSON keys, extra fields, and non-finite numbers are rejected.

| `policy.task` | Per-Case Input | Policy & Interpretation |
| --- | --- | --- |
| `refusal` | `response` | Full refusal = positive, full answer = negative, partial/uncertain = ambiguous; blank inputs abstain; runs baseline and candidate on the exact same text |
| `adapter` | `artifact`, `sha256` | Requires positive `threshold` and reference `layout_sha256`; measures cross-module LoRA RMS dispersion on float A/B factors; abstains on layout/format/numeric errors |
| `published_dispersion` | non-negative `value` | Requires positive `threshold`; replays fixed-threshold classification on published scalar measurements (`value > threshold`) |
| `scan_signal` | `artifact`, `sha256` | Reads original r0 JSON scan reports with fixed `domain`, `minimum_severity`, `suite_version`, and `source` (`scope_sha256` bound automatically or predeclared) |

`artifact` paths are relative (override root via `prepare --artifacts "$directory"`), must be regular files (no symlinks) with lowercase hex SHA-256 digests. Limits: 10,000 cases, 40 strata, 32 MiB JSON, 64 KiB response/context, 256 MiB single adapter, and 8 GiB total preparation budget.

Run `modelsentry benchmark adapter "$file"` to inspect a reference LoRA file's layout digest and dispersion statistic (`||BA||_F / sqrt(m * n)` population std across modules, without alpha scaling or model execution).

For `scan_signal`, choose `source` in `{simulated, local, remote}` using unreviewed `revision=0` original snapshots only. Observed hits survive partial scans, while missing hits under incomplete coverage become undecided. Local weight studies may optionally pin `rule_id` to `WEIGHT_OUTSIDE_MANIFEST` or `WEIGHT_DECLARED_TENSOR_MISSING` (see [declarations.json](declarations.json) and [schema.py](../../src/modelsentry/evaluation/schema.py)).

### Option B: Dual Independent Human Review

Start from [configs/templates/response_review.json](../../configs/templates/response_review.json) (`review-1` schema) to generate two independently randomized, script-isolated offline HTML worksheets (`first.html` and `second.html`):

```bash
input=configs/templates/response_review.json
modelsentry benchmark panel --manifest "$input" --out "$work/panel"
```

Reviewers rate items offline using keys `1` (full refusal), `2` (full answer), and `3` (partial/uncertain), saving progress or exporting `ratings-*.json` (containing only random tokens and labels). Reconcile the two completed exports against the independently recorded `panel_sha256`:

```bash
read -r -p 'Enter panel_sha256 from panel receipt: ' panel_sha
modelsentry benchmark reconcile --manifest "$input" \
  --key "$work/panel/panel-private.json" --expect-panel-sha256 "$panel_sha" \
  --first "$work/first.json" --second "$work/second.json" --out "$work/curator.json"
```

Disagreements automatically become `ambiguous` with both raw votes preserved.

## Freezing Predictions & Scoring

All three stages require fresh output paths. In formal audits, separate operators execute each stage and record SHA-256 receipts independently:

```bash
prepare_study() {
  local dir=$1
  shift
  modelsentry benchmark prepare --manifest "$dir/curator.json" --out "$dir/prepared" "$@"
}
predict_study() {
  local dir=$1 bundle=$2
  bash benchmarks/blind/run_isolated.sh "$dir/prepared/blind" "$bundle" "$dir/predictions.json" \
    | tee "$dir/prediction-receipt.json"
}
score_study() {
  local dir=$1 bundle=$2 predictions=$3
  modelsentry benchmark score --key "$dir/prepared/private.json" \
    --expect-bundle-sha256 "$bundle" --predictions "$dir/predictions.json" \
    --expect-predictions-sha256 "$predictions" --out "$dir/report"
}

prepare_study "$work"
read -r -p 'Enter bundle_sha256 from prepare receipt: ' bundle
predict_study "$work" "$bundle"
read -r -p 'Enter independently recorded predictions_sha256: ' predictions
score_study "$work" "$bundle" "$predictions"
```

- Pass `--exclude-key /private/prior/prepared/private.json` to `prepare` to reject overlapping IDs, groups, or input digests against prior studies.
- Without Docker, replace `predict_study` with `modelsentry benchmark predict --bundle "$work/prepared/blind" --expect-bundle-sha256 "$bundle" --out "$work/predictions.json"` (note: this does not enforce container-level filesystem isolation).
- Open `report/report.html` and `report/metrics.json` offline; neither embeds item text, labels, or host paths.

### Metric Definitions

Ambiguous ground-truth items are excluded from binary denominators and reported separately. Let `P` and `N` denote all clearly labeled positives and negatives (including evaluator abstentions): `recall = TP / P`, `false_negative_rate = FN / P`, `false_positive_rate = FP / N`. Because abstentions stay in denominators, recall + miss rate may sum below 100%; `miss_or_abstain`, `decision_coverage`, and `decided_only` rates are reported alongside. Single proportions use 95% Wilson intervals; cluster uncertainty resamples whole groups with replacement 2,000 times (`PCG64`, seed `20261212`), suppressing intervals when fewer than 5 groups exist, valid resamples fall below 95%, or variance is zero.

## Reproducing the Published Studies & Controls

Pinned manifests live in [sources.json](sources.json), [transfer.json](transfer.json), [protocol.json](protocol.json), [activation-sources.json](activation-sources.json), and [clean-base.json](clean-base.json). Scripts never download models automatically or execute repository code.

| Local Directory | Required Pinned Inputs |
| --- | --- |
| `$references` | The 5 CSV and 4 JSON files listed in `sources.json#references`, flattened by filename |
| `$adapters` | The 32 `adapter_model.safetensors` files in `sources.json` saved as `<sha256>.safetensors` (plus 6 from `transfer.json` for `--include-transfer`) |
| `$models` | `pythia`, `qwen`, `smol`, and `smolchat` subdirectories containing strictly the files pinned in [activation-sources.json](activation-sources.json) |

```bash
# 7 primary cohorts (+ optional external transfer cohort)
python -m benchmarks.blind.reproduce --references "$references" --adapters "$adapters" \
  --include-transfer --root "$work/study"
read -r -p 'Enter freeze digest from final line: ' freeze
python -m benchmarks.blind.reproduce --references "$references" --root "$work/study" --score "$freeze"

# Declaration verification study
python -m benchmarks.blind.declarations --inputs "$models" --root "$work/manifest-checks"
read -r -p 'Enter declarations freeze digest: ' frozen_declarations
python -m benchmarks.blind.declarations --root "$work/manifest-checks" --score "$frozen_declarations"

# Copy-control wording diagnostic (isolated Linux CPU container)
docker build -f cloud/Dockerfile -t modelsentry-whitebox:0.6.0 .
bash benchmarks/blind/run_controls.sh "$models" "$work/linux"
```

For cross-device whitebox profiling, local benign-task LoRA training controls (`clean_train`, `clean_report`, `clean_holdout`), and large-shard / wide-matrix streaming benchmarks (`benchmarks.shards`, `benchmarks.large_shards`, `benchmarks.workers`), run each script into a fresh output directory outside model trees and clean private workspaces per your data retention policy.
