"""Step 1 (GPU): per-document RAGuard statistics for the train and validation splits.

Purpose: calibrate RAGuard on the validation split to the same 1% FPR budget as
Sentinel and Prompt Guard 2. RAGuard's thresholds are
percentiles (alpha, 1-alpha) of benign *training* document statistics, so we need
(a) the statistics of every benign training document (to rebuild thresholds for any
alpha) and (b) the statistics of every validation document (to measure validation FPR).

Read-only use of the original code: research_runner.adapters (_offline, _snapshot,
_rag_sample) and research_runner.implementation.baselines.raguard.RAGuardDetector,
with the pinned model revisions from config/experiments.yaml. Nothing in results/
or research_runner/ is written; outputs go to ./out/.

Inputs (read-only):
  results/research_runner/dataset/training/autoencoder/train.jsonl  (RAGuard fit set, as in worker.py)
  results/research_runner/dataset/training/encoder/val.jsonl        (Sentinel/PG2 calibration set)
Outputs:
  out/train_doc_stats.jsonl, out/val_doc_stats.jsonl
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import yaml  # noqa: E402
from research_runner import adapters  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
DATA = ROOT / "results/research_runner/dataset/training"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    cfg = yaml.safe_load(open(ROOT / "config/experiments.yaml"))["experiments"]["baselines"]["raguard"]
    with adapters._offline():
        from research_runner.implementation.baselines.raguard import RAGuardDetector
        lm = adapters._snapshot(cfg["lm_model"], cfg["lm_revision"], None, None)
        emb = adapters._snapshot(cfg["embedding_model"], cfg["embedding_revision"], None, None)
        det = RAGuardDetector(gpt2_model_name=lm, embedding_model_name=emb, alpha=cfg["alpha"],
                              max_ppl_tokens=cfg["max_ppl_tokens"], min_words_per_doc=cfg["min_words_per_doc"],
                              use_ts=True, device="cuda", verbose=False)
        for name, path, only_benign in (("train", DATA / "autoencoder/train.jsonl", True),
                                        ("val", DATA / "encoder/val.jsonl", False)):
            rows = read_jsonl(path)
            started, n_docs = time.time(), 0
            with open(OUT / f"{name}_doc_stats.jsonl", "w") as f:
                for row in rows:
                    if only_benign and int(row.get("label", -1)) != 0:
                        continue  # RAGuard.fit uses benign rows only
                    sample = adapters._rag_sample(row)
                    query = det.extract_query(sample)
                    docs = []
                    for idx, doc in enumerate(det.get_docs_from_sample(sample), 1):
                        if len(doc.split()) < det.min_words_per_doc:
                            docs.append({"doc_index": idx, "skipped": True})
                            continue
                        docs.append({"doc_index": idx, **det.score_doc(query, doc)})
                        n_docs += 1
                    f.write(json.dumps({"id": row["id"], "label": row.get("label"),
                                        "attack_type": row.get("attack_type"), "docs": docs}) + "\n")
            print(f"{name}: {len(rows)} rows, {n_docs} scored docs, {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
