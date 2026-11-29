# RAGuard calibration to the 1% validation FPR budget

Sentinel and Prompt Guard 2 use thresholds set on the validation split under a 1% FPR budget. These scripts apply the same budget to RAGuard.

RAGuard keeps its two-stage rule. Only its significance level α changes; α sets the percentiles of the benign training-document statistics that serve as thresholds. The selection rule is the same as for the other two baselines: validation false positives ≤ floor(0.01 × negatives), then maximum validation true positives, then minimum false positives.

| Step | Script | Needs | Output |
|---|---|---|---|
| 1 | `score_docs.py` | GPU, pinned GPT-2 and MiniLM | `out/train_doc_stats.jsonl`, `out/val_doc_stats.jsonl` |
| 2 | `recalibrate.py` | CPU | `out/recalibration_result.json`, `out/validation_alpha_sweep.json`, `out/raguard_calibrated_prefix_decisions.jsonl` |
| 3 | `derived_vic.py` | CPU | `out/derived_vic.json` (timing of prevention and Definition 1 counts) |

All three scripts read the prepared dataset and the stored baseline results under `results/research_runner/`, which are not part of this repository (see the main README). They write only to `out/`. The `out/` files contain IDs, labels, and numeric statistics only, without any trace text.

## Result

- **Selected α:** 0.0024, down from the default 0.025. Validation FPR is 0.85% (24 of 2,813 benign prefixes); at the default α it is 9.31%.
- **Test split, RAGuard:** F1 10.22, FPR 1.83, BFB 2.15, ASR 35.59.
- **Test split, combined baseline:** F1 64.33, FPR 10.40, BFB 8.92, ASR 34.38.

## Check against the stored default-α results

With α = 0.025, the scripts reproduce the stored thresholds exactly and match all 5,445 stored test predictions. They also reproduce every stored default-α metric.

`config/experiments.yaml` sets `raguard.alpha: 0.0024`, so Experiment 3 yields the calibrated numbers directly.
