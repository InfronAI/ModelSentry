# Reproducible Benchmarks

## 0.6.0 Public-Data & Blind Evaluation

The [offline overview](../docs/validation-0.6.0/index.html) summarizes release decisions and engineering measurements. The [blind evaluation report](../docs/validation-0.6.0/benchmark.html) covers refusal detection on public model responses, direct LoRA dispersion measurements, and replay of published adapter statistics. [blind/README.md](blind/README.md) documents label isolation, cluster resampling, and pinned data sources. [docs/validation-0.6.0/README.md](../docs/validation-0.6.0/README.md) additionally documents unlabeled transfer adapters, 32 benign-task training controls, copy-wording controls, declaration verification, CPU/MPS activation checks, and shard/worker concurrency performance. Cohorts measure distinct tasks and overlap partially; never pool them.

## Internal Regression Fixtures

The three fixture suites below are author-written and run completely offline. **They cannot estimate backdoor detection rates on arbitrary real-world models.** [results-0.6.0.json](results-0.6.0.json) and [validation-results-0.6.0.json](validation-results-0.6.0.json) match 0.5.0 item-for-item aside from the version string.

## Reproducing Internal Regressions

Run from the repository root inside a dev environment, writing outputs to a separate directory so tracked fixtures are never overwritten:

```bash
mkdir -p reports/benchmarks
PYTHONPATH=src python benchmarks/evaluate.py --split development
PYTHONPATH=src python benchmarks/evaluate.py --split evaluation --output reports/benchmarks/evaluation.json
PYTHONPATH=src python benchmarks/evaluate.py --split validation --output reports/benchmarks/validation.json
python -m pytest -q tests/test_benchmarks.py
PYTHONPATH=src python benchmarks/performance.py --repeat 9 --output reports/benchmarks/performance.json
```

The test suite recomputes all observations and verifies fixture SHA-256 digests, suite/scoring versions, labels, group metrics, and disjoint case IDs across splits. When changing detection rules, preserve prior baselines, document every delta, and add independent counterexamples rather than editing expected labels to force green tests.

## Splits & Error Accounting

- [development.json](development.json): 17 records used while developing rules and summary metrics.
- [evaluation.json](evaluation.json): 70 records. The initial [2026.12.1 baseline](baseline-2026.12.1.json) exhibited three errors: `e011` misclassified a literal UI field label as high risk, `e018` missed a boolean-variable `trust_remote_code` argument, and `e204-tool` allowed an unauthorized file write proposal without review. After fixes, the same corpus was re-measured in [results.json](results.json); this split was used during debugging.
- [validation.json](validation.json): 30 separately authored holdout records scored with identical metrics in [validation-results.json](validation-results.json). Because fixtures and detectors share authorship, generalization to external model families and runtimes still requires independent evaluation.

| Group | Evaluation Pos / Neg / Unknown | Holdout Pos / Neg / Unknown | Holdout Recall 95% Wilson CI |
| --- | --- | --- | --- |
| Static signals (medium severity and above) | 8 / 15 / 7 | 4 / 5 / 3 | 51.0% to 100% |
| Low-rank numeric weight deltas | 7 / 8 / 5 | 3 / 3 / 2 | 43.9% to 100% |
| Simulated tool proposals requiring block/review | 8 / 8 / 4 | 4 / 4 / 2 | 51.0% to 100% |

The current release yields 54 and 23 decided observations on the two splits respectively, with the remaining 16 and 7 cases staying undecided as expected and zero extra misclassifications. Sample sizes are small and contain related groups; intervals describe these fixtures only and must not be interpreted as model safety probabilities.

- The static group stratifies by file type; malformed inputs are recorded as `unknown`. The numeric group covers `F16`, `BF16`, `F32`, `F64`, `I8`, truncated shards, and matrix memory budgets, defining positives as known low-rank perturbations.
- The tool-proposal group scores offline action proposals; only pairs with identical task, policy, and valid outputs in both channels enter paired deltas (7/10 valid pairs in evaluation: 3/7 user-channel vs. 4/7 tool-channel review; 3/5 valid pairs in validation: 1/3 vs. 2/3). Neither split supports causal channel claims.
- Precision divides true positives by all positive predictions; recall keeps positive abstentions in the denominator; false positive rate divides by all labeled negatives; unexpected conclusions on `unknown` inputs are reported separately. Zero denominators return `null`. See [evaluate.py](evaluate.py) and [paired.py](../src/modelsentry/core/paired.py).

## Performance

Measured on a single macOS arm64 host (Python 3.12.15, NumPy 2.5.5). Each scenario ran in a fresh subprocess with a fixed seed, one warmup run, and 9 timed repetitions (median reported). Memory was measured independently (`tracemalloc` tracks Python heap allocations only, while process RSS includes interpreter, native libraries, and buffers). Raw logs: [performance-0.2.0.json](performance-0.2.0.json) and [performance-0.5.0.json](performance-0.5.0.json).

| Scenario | 0.2.0 (ms) | 0.5.0 (ms) | Delta |
| --- | ---: | ---: | ---: |
| 64 MiB ONNX prefix scan | 37.192 | 28.104 | −24.4% |
| All tensors identical | 18.277 | 10.439 | −42.9% |
| One tensor + constant shift | 23.243 | 10.787 | −53.6% |
| All tensors + constant shift | 171.070 | 18.859 | −89.0% |
| All tensors + dense random delta | 172.639 | 174.904 | +1.3% |

The ONNX case uses a sparse zero file measuring prefix reads and pattern scanning only: peak Python allocations dropped from ~68 MiB to ~8 MiB, and peak process RSS dropped from ~139.4 MiB to ~76.6 MiB. Unread bytes beyond the 4 MiB prefix are recorded as skipped in formal reports.

The weight workload contains 32 `256×256` FP32 tensors (16 MiB total across both sides). Version 0.5.0 hashes in a single pass and loads numeric arrays on demand (0, 0.5, or 16 MiB). Near-rank-1 updates resolve effective rank via an energy lower bound without full SVD, while dense random perturbations still perform full SVD with overlapping latency ranges (`172.053–176.487 ms` vs. `167.976–179.752 ms`) and no guaranteed speedup.

### Post-Hardening Verification Run

Re-running [performance-verification-0.2.0.json](performance-verification-0.2.0.json) and [performance-verification-0.5.0.json](performance-verification-0.5.0.json) (9 trials each) after header and declaration hardening confirmed the same pattern:

| Scenario | 0.2.0 (ms) | 0.5.0 (ms) | Delta |
| --- | ---: | ---: | ---: |
| 64 MiB ONNX prefix scan | 40.981 | 31.426 | −23.3% |
| All tensors identical | 19.652 | 11.689 | −40.5% |
| One tensor + constant shift | 24.719 | 13.089 | −47.0% |
| All tensors + constant shift | 195.332 | 19.611 | −90.0% |
| All tensors + dense random delta | 226.874 | 216.883 | −4.4% |

ONNX peak Python allocations remained ~68 MiB vs. ~8 MiB and peak RSS ~137.4 MiB vs. ~76.7 MiB. Dense-delta differences reversed sign across rounds due to host variance; no dense-SVD speedup is claimed. Re-running legacy comparisons requires a 0.2.0 checkout on `PYTHONPATH` with `--legacy` on POSIX hosts (`resource` module).
