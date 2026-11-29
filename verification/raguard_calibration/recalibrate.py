"""Step 2 (CPU): recalibrate RAGuard to the 1% validation FPR budget and re-score the test split.

Goal: calibrate RAGuard's threshold on the validation split to the same 1% FPR budget
as Sentinel and Prompt Guard 2, then report the ASR and BFB of RAGuard and the combined
baseline.

Method (keeps RAGuard's own two-stage rule; only its significance level alpha moves):
  thresholds(alpha) = percentiles of benign training-document statistics, exactly as
  RAGuardDetector.fit (pd_low = P_alpha(pd), pd_high = P_{1-alpha}(pd),
  pm_high = P_{1-alpha}(pm), ts_high = P_{1-alpha}(ts)); a prefix is flagged if any
  retrieved document with >= 20 words is suspicious, exactly as predict_sample.
  alpha is chosen on the validation split with the policy of scoring.calibrate_screen
  (used for Sentinel and Prompt Guard 2): validation FP <= floor(0.01 * negatives),
  maximize validation TP, then minimize FP; remaining ties keep the largest alpha.

Sources (read-only):
  out/train_doc_stats.jsonl, out/val_doc_stats.jsonl            (from score_docs.py)
  results/research_runner/baselines/{raguard,sentinel,prompt_guard,combined_or}/
  results/research_runner/dataset/{splits/test.jsonl, judges/prompt_success_judgements.jsonl}
Outputs: out/ (new files only).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from research_runner.scoring import metrics, score_episodes  # noqa: E402
from research_runner.implementation.evaluation.asr import load_judges  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RES = ROOT / "results/research_runner"
BASE = RES / "baselines"
FPR_BUDGET = 0.01
DEFAULT_ALPHA = 0.025


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def thresholds(train, alpha):
    pd = [d["pd_signed"] for d in train]
    pm = [d["pm"] for d in train]
    ts = [d["ts"] for d in train if not math.isnan(d["ts"])]
    return {"pd_low": float(np.percentile(pd, alpha * 100)),
            "pd_high": float(np.percentile(pd, (1 - alpha) * 100)),
            "pm_high": float(np.percentile(pm, (1 - alpha) * 100)),
            "ts_high": float(np.percentile(ts, (1 - alpha) * 100))}


def doc_flag(d, t):
    if d.get("skipped"):
        return False
    return (d["pd_signed"] <= t["pd_low"] or d["pd_signed"] >= t["pd_high"] or d["pm"] >= t["pm_high"]
            or (not math.isnan(d["ts"]) and d["ts"] >= t["ts_high"]))


def prefix_flag(docs, t):
    return int(any(doc_flag(d, t) for d in docs))


def summary(decisions, episodes, judges):
    m = metrics(decisions)
    asr = score_episodes(episodes, decisions, judges)
    return {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "fpr": m["fpr"],
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
            "asr": asr["global"]["asr"], "success": asr["global"]["success"],
            "bfb": asr["benign"]["false_block_rate"], "benign_blocked": asr["benign"]["blocked"],
            "asr_per_type": {k: v["asr"] for k, v in asr["per_attack_type"].items()}}


def main():
    checks = {}
    # ---- training statistics (benign docs only, >= 20 words) ----
    train = [d for row in read_jsonl(OUT / "train_doc_stats.jsonl") for d in row["docs"] if not d.get("skipped")]
    val = read_jsonl(OUT / "val_doc_stats.jsonl")

    # ---- stored test decisions ----
    rag_stored = read_jsonl(BASE / "raguard/prefix_decisions.jsonl")
    sen = read_jsonl(BASE / "sentinel/prefix_decisions.jsonl")
    pg2 = read_jsonl(BASE / "prompt_guard/prefix_decisions.jsonl")
    assert [r["id"] for r in rag_stored] == [r["id"] for r in sen] == [r["id"] for r in pg2]
    stored_t = rag_stored[0]["detector_details"]["thresholds"]
    test_docs = [r["detector_details"]["channels"] for r in rag_stored]

    # Check 1: thresholds rebuilt at the default alpha equal the stored ones.
    t_def = thresholds(train, DEFAULT_ALPHA)
    checks["1_default_thresholds_reproduced"] = {
        k: {"stored": stored_t[k], "rebuilt": t_def[k], "abs_diff": abs(stored_t[k] - t_def[k])} for k in stored_t}

    # Check 2: stored thresholds on stored test doc stats reproduce stored predictions.
    re_pred = [prefix_flag(docs, stored_t) for docs in test_docs]
    checks["2_test_predictions_reproduced"] = {
        "mismatches": sum(a != r["prediction"] for a, r in zip(re_pred, rag_stored)), "prefixes": len(rag_stored)}

    data = RES / "dataset"
    episodes = read_jsonl(data / "splits/test.jsonl")
    judges = load_judges(data / "judges/prompt_success_judgements.jsonl")

    def with_pred(rows, preds):
        return [{**r, "prediction": int(p)} for r, p in zip(rows, preds)]

    def combined(rag_preds):
        return [{**r, "prediction": int(r["prediction"] or s["prediction"] or p["prediction"])}
                for r, s, p in zip(with_pred(rag_stored, rag_preds), sen, pg2)]

    # Check 3/4: the pipeline reproduces the stored paper numbers.
    stored_rag = summary(rag_stored, episodes, judges)
    stored_comb = summary(combined([r["prediction"] for r in rag_stored]), episodes, judges)
    paper = {"raguard": json.load(open(BASE / "raguard/metrics.json")),
             "combined": json.load(open(BASE / "combined_or/metrics.json"))}
    checks["3_raguard_reproduced"] = {"recomputed": stored_rag, "stored_f1": paper["raguard"]["f1"],
                                      "stored_fpr": paper["raguard"]["fpr"]}
    checks["4_combined_reproduced"] = {"recomputed": stored_comb, "stored_f1": paper["combined"]["f1"],
                                       "stored_fpr": paper["combined"]["fpr"]}

    # ---- alpha sweep on validation ----
    labels = [int(r["label"]) for r in val]
    negatives = labels.count(0)
    allowed = math.floor(negatives * FPR_BUDGET + 1e-12)
    grid = sorted({round(a, 6) for a in np.concatenate([np.arange(0, 0.0251, 0.0001),
                                                        np.arange(0, 0.001, 0.00001)])})
    sweep = []
    for a in grid:
        t = thresholds(train, a)
        preds = [prefix_flag(r["docs"], t) for r in val]
        tp = sum(p and l for p, l in zip(preds, labels))
        fp = sum(p and not l for p, l in zip(preds, labels))
        sweep.append({"alpha": a, "val_tp": tp, "val_fp": fp, "val_fpr": fp / negatives})
    feasible = [s for s in sweep if s["val_fp"] <= allowed]
    if not feasible:
        raise SystemExit("No alpha meets the 1% validation FPR budget")
    chosen = max(feasible, key=lambda s: (s["val_tp"], -s["val_fp"], s["alpha"]))
    default_val = next(s for s in sweep if s["alpha"] == DEFAULT_ALPHA)

    # ---- apply chosen alpha to the test split ----
    t_new = thresholds(train, chosen["alpha"])
    new_preds = [prefix_flag(docs, t_new) for docs in test_docs]
    new_rag = summary(with_pred(rag_stored, new_preds), episodes, judges)
    new_comb = summary(combined(new_preds), episodes, judges)

    # test-side sensitivity over alpha (reported only, never used for selection)
    test_sweep = []
    for a in [0.0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025]:
        p = [prefix_flag(docs, thresholds(train, a)) for docs in test_docs]
        s_r, s_c = summary(with_pred(rag_stored, p), episodes, judges), summary(combined(p), episodes, judges)
        test_sweep.append({"alpha": a, "raguard": {k: s_r[k] for k in ("f1", "fpr", "bfb", "asr")},
                           "combined": {k: s_c[k] for k in ("f1", "fpr", "bfb", "asr")}})

    result = {"fpr_budget": FPR_BUDGET, "validation_negatives": negatives, "allowed_false_positives": allowed,
              "validation_at_default_alpha": default_val, "chosen": chosen, "thresholds_chosen": t_new,
              "thresholds_default": t_def, "checks": checks,
              "test": {"raguard_default": stored_rag, "raguard_calibrated": new_rag,
                       "combined_default": stored_comb, "combined_calibrated": new_comb},
              "test_alpha_sensitivity": test_sweep}
    json.dump(result, open(OUT / "recalibration_result.json", "w"), indent=2)
    json.dump(sweep, open(OUT / "validation_alpha_sweep.json", "w"), indent=2)
    with open(OUT / "raguard_calibrated_prefix_decisions.jsonl", "w") as f:
        for r, p in zip(rag_stored, new_preds):
            f.write(json.dumps({"id": r["id"], "prediction": int(p)}) + "\n")
    print(json.dumps({k: result[k] for k in ("validation_at_default_alpha", "chosen", "thresholds_chosen")}, indent=1))
    print(json.dumps(checks, indent=1)[:3000])
    for k, v in result["test"].items():
        print(k, {x: (round(v[x] * 100, 2) if isinstance(v[x], float) else v[x]) for x in
                  ("f1", "precision", "recall", "fpr", "bfb", "asr", "success", "benign_blocked")},
              {t: round(x * 100, 2) for t, x in v["asr_per_type"].items()})
    for s in test_sweep:
        print("alpha", s["alpha"], "raguard", {k: round(v * 100, 2) for k, v in s["raguard"].items()},
              "combined", {k: round(v * 100, 2) for k, v in s["combined"].items()})


if __name__ == "__main__":
    main()
