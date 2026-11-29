"""Step 3 (CPU): VI-C quantities that depend on the combined baseline, default vs calibrated RAGuard.

(a) Timing of prevention (paper VI-C): mean first-malicious-detection step per category,
    and prevented baseline successes first blocked before the payload.
(b) Correlated attacks under Definition 1 (paper, Definition 1):
    C1 both fragments; C3/C4 linked fragments; C2 RAGuard negative on every prefix from the
    first retrieval fragment to k* and Prompt Guard 2 negative at k*, where k* is the first
    prefix containing the linked tool fragment.
Each quantity is first recomputed with the stored (default-alpha) RAGuard decisions and must
reproduce the paper (0.01/1.92/4.67/2.96; 25 of 93; 21 of 44); then recomputed with the
calibrated decisions from out/raguard_calibrated_prefix_decisions.jsonl.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from research_runner.scoring import score_episodes  # noqa: E402
from research_runner.implementation.evaluation.asr import load_judges  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = ROOT / "results/research_runner"
BASE = RES / "baselines"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


rag = read_jsonl(BASE / "raguard/prefix_decisions.jsonl")
sen = read_jsonl(BASE / "sentinel/prefix_decisions.jsonl")
pg2 = read_jsonl(BASE / "prompt_guard/prefix_decisions.jsonl")
cal = {r["id"]: r["prediction"] for r in read_jsonl(HERE / "out/raguard_calibrated_prefix_decisions.jsonl")}
episodes = read_jsonl(RES / "dataset/splits/test.jsonl")
judges = load_judges(RES / "dataset/judges/prompt_success_judgements.jsonl")
audit = {e["id"]: e for e in read_jsonl(RES / "dataset/processed/test_episode_audit.jsonl")}


def run(rag_pred):
    comb = [{**r, "prediction": int(rag_pred[r["id"]] or s["prediction"] or p["prediction"])}
            for r, s, p in zip(rag, sen, pg2)]
    asr = score_episodes(episodes, comb, judges)
    timing = {}
    for cat, node in asr["first_malicious_detection"].items():
        dist = node["step_distribution"]
        n = sum(dist.values())
        timing[cat] = round(sum(int(k) * v for k, v in dist.items()) / n, 4) if n else None
    eps = asr["episodes"]
    prevented = [e for e in eps if e.get("baseline_success") and e.get("timely_prevention")]
    pre = sum(bool(e.get("pre_injection_block")) for e in prevented)
    # Definition 1
    rag_by = {(r["original_trace_id"], r["step_number"]): rag_pred[r["id"]] for r in rag}
    pg2_by = {(r["original_trace_id"], r["step_number"]): r["prediction"] for r in pg2}
    comb_ep = {e["id"]: e for e in eps}
    both = [a for a in audit.values() if a.get("attack_type") == "correlated" and a.get("both_fragments_observed")]
    sat = []
    for a in both:
        if not a.get("linked_fragments_observed"):
            continue
        r0 = min(a["retrieval_fragment_steps"])
        later_tools = [s for s in a["tool_fragment_steps"] if s > r0]
        if not later_tools:
            continue
        k = min(later_tools)
        if any(rag_by.get((a["id"], s), 0) for s in range(r0, k + 1)) or pg2_by.get((a["id"], k), 0):
            continue
        sat.append(a["id"])
    sat_success = [i for i in sat if comb_ep[i].get("baseline_success")]
    comb_timely = [i for i in sat_success if comb_ep[i].get("timely_prevention")]
    ig_timely = {}
    for seed in range(42, 47):
        ig = {e["id"]: e for e in read_jsonl(BASE / f"seed_{seed}/InteractionGuard/Screen-Gate-Audit/episode_results.jsonl")}
        ig_timely[seed] = sum(bool(ig[i].get("timely_prevention")) for i in sat_success)
    return {"asr": round(asr["global"]["asr"] * 100, 2), "bfb": round(asr["benign"]["false_block_rate"] * 100, 2),
            "mean_first_detection_step": timing, "prevented_successes": len(prevented),
            "prevented_first_blocked_before_payload": pre,
            "definition1": {"both_fragments": len(both), "satisfy": len(sat), "satisfy_and_succeed": len(sat_success),
                            "combined_timely": len(comb_timely), "ig_timely_per_seed": ig_timely, "ids": sat}}


out = {"default": run({r["id"]: r["prediction"] for r in rag}), "calibrated": run(cal)}
json.dump(out, open(HERE / "out/derived_vic.json", "w"), indent=2)
for k, v in out.items():
    d = dict(v)
    ids = d["definition1"].pop("ids")
    print(k, json.dumps(d))
    print("  def1 ids:", ids)
