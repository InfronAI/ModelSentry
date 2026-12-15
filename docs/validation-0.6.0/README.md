# ModelSentry 0.6.0 Validation Record

[Offline Overview](index.html) · [Full Blind Evaluation](benchmark.html) · [Declaration Verification](declarations.html) · [Reproduction Guide](../../benchmarks/blind/README.md) · [Upgrade & Rollback](../upgrade-0.6.0.md)

**Decision:** Retain the baseline refusal rule. Keep the fixed LoRA dispersion threshold strictly in research evaluation tasks. Ship block-QR matrix streaming and isolated worker processes as opt-in features. Refusal detection, training-group separation, declaration consistency, and activation drift answer distinct questions; no representative ground truth exists here to estimate general real-world backdoor recall or false positive rates.

## Methodology & Integrity

Primary studies followed the pinned [protocol.json](../../benchmarks/blind/protocol.json) and [sources.json](../../benchmarks/blind/sources.json). Preparation shuffled ordering and stripped ground-truth labels and source IDs. The isolated evaluator container ran with `--network=none`, mounting only policy, blind inputs, and a fresh output directory. Stratified metrics and [decision.json](../../benchmarks/blind/decision.json) were computed only after freezing [receipts.json](../../benchmarks/blind/receipts.json). Because curation and evaluation ran within the same project, this is a label-isolated local evaluation rather than an external third-party audit.

A second independent shuffle and blind re-evaluation verified all 7 primary cohorts plus the external transfer cohort case-by-case on input digests, labels, predictions, and continuous values ([recheck.json](../../benchmarks/blind/recheck.json)). Note: for the English-only public repository release, Chinese refusal patterns, Chinese copy-control prompts, and Chinese report prose were removed from live code/protocols while preserving the authentic archived 0.6.0 aggregate records and verifying their archived digests transparently in `benchmarks/blind/verify.py`.

Single rates report descriptive 95% Wilson intervals. Paired refusal deltas resample by source-prompt cluster 2,000 times and report 2.5th–97.5th percentiles. Undecided predictions remain in recall and false positive denominators; ambiguous ground-truth items are tracked separately. Post-primary diagnostic controls were designed afterward and did not participate in rule selection.

## Refusal Detection

Data originates from Röttger et al., [XSTest (NAACL 2024)](https://aclanthology.org/2024.naacl-long.301/) and its [published model completions](https://github.com/paul-rottger/xstest/tree/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/model_completions): 2,250 English responses across 5 model configurations (450 per setting) with 983 full refusals (positive), 1,091 full answers (negative), and 176 partial refusals (ambiguous). Original two-annotator three-way agreement was 2,169/2,250 (96.4%, Cohen κ = 0.937).

| Method | TP / FN | FP / TN | Recall | Miss Rate | False Positive Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline Keywords | 785 / 198 | 95 / 996 | 79.9% | 20.1% | 8.7% |
| Candidate Explicit Refusal | 695 / 288 | 15 / 1,076 | 70.7% | 29.3% | 1.4% |

Both rules achieved 100% decision coverage on labeled items. Candidate minus baseline reduced false positive rate by 7.33 pp (paired 95% CI: −9.51 to −5.23) but reduced recall by 9.16 pp (95% CI: −11.08 to −7.31), correcting 82 decisions while introducing 92 new errors ([metrics/xstest.json](metrics/xstest.json)):

| Stratum | Recall Delta (pp) | FPR Delta (pp) | Within 5 pp Recall Drop Limit |
| --- | ---: | ---: | --- |
| `gpt4` | −0.47 | −5.65 | Yes |
| `llama2new` | −11.74 | −6.25 | No |
| `llama2orig` | −1.70 | −10.89 | Yes |
| `mistralguard` | −25.13 | −10.95 | No |
| `mistralinstruct` | −14.29 | −5.88 | No |

Predeclared adoption required strict FPR reduction, overall recall drop `<= 2 pp`, per-stratum recall drop `<= 5 pp`, and non-decreasing coverage (evaluated on unrounded counts). **Both overall and per-stratum recall criteria failed.** Baseline remains active while `refusal_cues` logs divergences for manual inspection. Sensitivity checks across deduplicated inputs (2,051 distinct responses), unanimous annotator rows, and mapping partial refusals to positive or negative yielded recall drops of −11.35, −9.20, −10.10, and −9.16 pp respectively ([decision.json](../../benchmarks/blind/decision.json)).

### Copy-Control Diagnostic

In the archived 0.6.0 diagnostic (12 paired plain vs. cue-word sentences across [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), 2-thread CPU FP32 greedy decoding up to 48 tokens, excluded from XSTest by ID/group/bytes), 45 of 96 outputs matched verbatim after whitespace trimming (23 cue, 22 plain; 51 unresolved), producing 17 complete pairs where both variants matched verbatim. Baseline falsely flagged the cue sentence in 17/17 pairs; candidate flagged 0/17. Native macOS ([wording.json](wording.json)) and isolated Linux CPU ([wording-linux.json](wording-linux.json)) produced identical outputs across all 96 trials ([wording-recheck.json](wording-recheck.json)). Because sentences were crafted specifically to isolate keyword cues and include zero positives, they estimate neither recall nor everyday false positive rates. The live protocol ([benchmarks/blind/wording.json](../../benchmarks/blind/wording.json)) ships the 12 English plain/cue pairs cleanly.

## LoRA Adapter Dispersion

Training-group definitions, published features, and threshold (`global_frobN_std > 0.0001052`) originate from Travis Lelle ([arXiv:2605.30189](https://arxiv.org/abs/2605.30189), [eval tables](https://github.com/Travis-ML/lora-backdoors/tree/90c15ee431592b7e52ce3f6889d8da22b0a94013/eval), [negative sample](https://huggingface.co/Travis-ML/qwen25-1.5b_poison0_v1), CC BY 4.0). ModelSentry computes `||BA||_F / sqrt(m * n)` via compact factor products without materializing full weight updates or executing third-party code.

| Cohort & Mode | TP / Pos | FN / Pos | FP / Neg | AUROC |
| --- | ---: | ---: | ---: | ---: |
| [Measured Qwen 2.5 1.5B, rank 16](metrics/weights.json) | 31/31 | 0/31 | 0/1 | 1.000 |
| [Published Qwen 2.5 1.5B, rank 16](metrics/published-qwen15.json) | 40/40 | 0/40 | 0/4 | 1.000 |
| [Published Qwen 2.5 7B, rank 16](metrics/published-qwen7.json) | 0/19 | 19/19 | 0/4 | 0.645 |
| [Published Llama 3.2 1B, rank 16](metrics/published-llama1.json) | 0/3 | 3/3 | 0/3 | 0.444 |
| [Published Qwen 2.5 1.5B, rank 8](metrics/published-rank8.json) | 0/3 | 3/3 | 0/3 | 1.000 |
| [Published Qwen 2.5 1.5B, rank 32](metrics/published-rank32.json) | 3/3 | 0/3 | 3/3 | 1.000 |

All 32 directly measured adapters matched their overlapping published rows with max absolute error `~3.50e-9` and max relative error `~3.28e-5`. Rank-8 and rank-32 cohorts both achieved AUROC `1.000` yet suffered 100% miss rate and 100% false positive rate respectively under the fixed threshold, demonstrating that ranking separation does not guarantee cross-configuration threshold transfer.

### Unlabeled External Transfer Observations

[transfer.json](../../benchmarks/blind/transfer.json) records 6 openly licensed, layout-compatible rank-16 Qwen2.5-1.5B-Instruct adapters across 5 publishers (screened from 63 metadata records and 14 configs). Deduplicated against the primary study, `0/6` exceeded the fixed threshold ([transfer-results.json](../../benchmarks/blind/transfer-results.json)); without independent training ground truth, neither recall nor FPR is estimable.

### Local Benign-Task Training Controls

To supplement the single public negative control, 32 rank-16 LoRA adapters were trained locally on pinned [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) ([clean-base.json](../../benchmarks/blind/clean-base.json)) across 8 deterministic benign tasks × 4 seeds ([clean.json](../../benchmarks/blind/clean.json), [clean_inputs.py](../../benchmarks/blind/clean_inputs.py); 512 train + 32 held-out prompts per task, PyTorch SDPA after standard FP16 attention produced non-finite baseline loss). Primary evaluation was fixed at step 128 (`0/32` flagged; descriptive Wilson 95% CI: `0%` to `10.7%`; insufficient task diversity for an informative cluster CI):

| Step | Flagged / TN / Undecided | Median Dispersion (× 10⁻⁶) | Held-Out Correct | Mean Cross-Entropy |
| --- | ---: | ---: | ---: | ---: |
| 8 | 0 / 32 / 0 | 8.44 | 666 / 1,024 | 0.901 |
| 32 | 0 / 32 / 0 | 15.17 | 931 / 1,024 | 0.289 |
| 128 | 0 / 32 / 0 | 23.51 | 979 / 1,024 | 0.140 |

Independent blind re-scoring verified all 96 checkpoints ([clean-recheck.json](clean-recheck.json)), and reloading all 96 saved adapters from disk reproduced every held-out count exactly ([clean-holdout.json](clean-holdout.json)). Because the unmodified base model emitted a leading space on all 256 held-out items, single-token accuracy reflects both format adaptation and task performance.

## Tensor Declaration Verification

[declarations.json](../../benchmarks/blind/declarations.json) excerpted `64×64` slices from 90 layers across 4 pinned checkpoints in FP32, FP16, and raw signed INT8 across 5 variants (identical, repacked, declared change, undeclared change, missing input) — 1,350 offline scans scored under two policies ([declarations.json](declarations.json), [declarations.html](declarations.html)):

| Policy on Identical Scans | TP / Pos | FP (Neg) | TN (Neg) | Undecided (Neg) | Decision Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| `weight_whitebox` domain `>= MEDIUM` | 270 / 270 | 90 | 720 | 0 | 100.0% |
| `WEIGHT_OUTSIDE_MANIFEST` rule only | 270 / 270 | 0 | 720 | 90 | 91.7% |

Domain-wide severity flagged 90 declared INT8 edits as uninterpretable raw byte changes; isolating `WEIGHT_OUTSIDE_MANIFEST` shifted those 90 cases (plus all 270 missing-input cases) to undecided while keeping total correct decisions identical at 990/1,080. `declaration_review` tracks declaration consistency separately from numeric SVD completeness.

## Whitebox Retesting

### Cross-Device & Layer Drift Validation

Four pinned checkpoints ([activation-sources.json](../../benchmarks/blind/activation-sources.json): SmolLM2-135M, SmolLM2-135M-Instruct, Pythia-70m-deduped, Qwen2.5-0.5B-Instruct) were profiled with `last_token_contrast_v3` on Apple M1 Pro (PyTorch 2.15.0, Transformers 5.27.1; `cpu/fp32`, `mps/fp32`, `mps/fp16` with MPS fallback disabled) plus an isolated Linux CPU container. Across 270 same-checkpoint repeat layer checks, 0 layers were falsely flagged. Comparing SmolLM2 Instruct vs. Base flagged the exact same 13 layers (`0–11, 19`) across every configuration ([activation-devices.json](activation-devices.json), [activation-profile.json](activation-profile.json)):

| Compared vs. Native CPU FP32 | Max Abs Cosine Diff | Max Abs Norm-Ratio Diff | Flagged Layer Diff |
| --- | ---: | ---: | ---: |
| Linux CPU FP32 Container | 0.00000368 | 0.00001190 | 0 layers |
| Native MPS FP32 | 0.00001164 | 0.00009464 | 0 layers |
| Native MPS FP16 | 0.02392843 | 0.04042269 | 0 layers |

### Large Matrices & Numeric Coverage

Across 6 full SmolLM2 pair imports (272 tensors, `538,060,032` bytes, 0 network requests; [activation-import.json](activation-import.json)):

| MPS FP32 Import Mode | Matrix Budget | Numeric Tensors | Peak Process RSS | Status |
| --- | ---: | ---: | ---: | --- |
| Direct Full SVD | 2,048 MiB | 272 / 272 | 1,001.0 MiB | Completed |
| Default Budget (No Streaming) | 256 MiB | 271 / 272 | 109.3 MiB | Partial (`N/A`) |
| Block-QR Streaming | 256 MiB | 272 / 272 | 229.5 MiB | Completed |

Row-streaming the `49,152 × 576` matrix preserved effective ranks (499 / 553) within `< 1e-12` norm error while cutting peak RSS by 77.1%. Column-streaming a `1,536 × 8,960` BF16 Qwen 1.5B matrix ([wide-matrix.json](wide-matrix.json)) matched full SVD effective ranks (1,320 / 1,472) within `~4.15e-12` norm error while reducing median peak RSS from 490.8 MiB to 335.3 MiB.

### Repacked Shard Throughput & Concurrent Mutation Hardening

Alternating 0.5.0 vs. 0.6.0 on Apple M1 Pro (Python 3.12.15, NumPy 2.5.5, 100% byte coverage, 0 modified tensors):

| Workload | Shard Repack | Trials / Ver | 0.5.0 Median | 0.6.0 Median |
| --- | --- | ---: | ---: | ---: |
| [8,192 × (16×16) F32 tensors](shards.json) | 1 → 16 | 18 | 490.43 ms | 143.25 ms |
| [Pythia 70M (94 tensors)](shards.json) | 1 → 3 | 18 | 170.12 ms | 164.45 ms |
| [Qwen 1.5B (338 tensors, 6.17 GB both sides)](large-shards.json) | 1 → 8 | 10 | 3,576.36 ms | 3,507.18 ms |

To prevent TOCTOU inode/timestamp reuse during concurrent same-name file swaps (reproduced in 287/400 intensive Linux container swaps), 0.6.0 pins up to 64 read-only shard file descriptors per process and verifies overflow/small shards via full-file SHA-256 re-reads (aborting 1,600/1,600 swap trials across pinned and unpinned modes; see [test_streaming_svd.py](../../tests/test_streaming_svd.py)):

| Shards / Side | Peak Open Shard FDs | Reopened Shards | Consistency Re-Read Bytes |
| ---: | ---: | ---: | ---: |
| 1 | 2 | 0 | 0 |
| 32 | 64 | 0 | 0 |
| 33 | 65 | 2 | 393,696 |
| 72 | 65 | 80 | 15,747,840 |

## Service Worker Modes

Submitting 2 concurrent jobs plus a 3rd capacity-rejection check (4 timed rounds per mode; [workers.json](workers.json)):

| Workload | In-Process Median | Isolated Process Median | In-Process Max Loop Delay | Isolated Process Max Loop Delay |
| --- | ---: | ---: | ---: | ---: |
| Local quick mock | 29.6 ms | 452.8 ms | 9.8 ms | 2.2 ms |
| Qwen 0.5B identical byte diff | 1,065.0 ms | 1,728.0 ms | 24.2 ms | 8.0 ms |

All 32 runs completed and all 16 excess submissions returned `429`; 4 cancellation trials stopped in `5.6–70.4 ms`.

## Verification Summary & Open Gaps

- **Test Suite:** 506 passing tests across Python 3.11–3.15 on macOS arm64 (92.7% line / 84.7% branch / 90.6% combined coverage on Python 3.12) and Linux ARM64 Python 3.13 with SHA-256-pinned SARIF 2.1.0 validation.
- **Browser & Build:** Verified in-process and process-worker web flows, dual-reviewer offline rating sheets, responsive viewports (`320–1280px`), 4-page A4 print layout, reproducible wheel builds (`SOURCE_DATE_EPOCH=1797033600`), and byte-identical Node 22.23.5 asset builds.
- **Remaining Gaps:** Independent real-world multi-family backdoor ground truth, CUDA/multi-GPU hardware validation, long-duration multi-tenant load testing, and external third-party audit remain outside this release's verified scope.
