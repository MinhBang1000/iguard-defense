# InteractionGuard

InteractionGuard is a defense for tool-using LLM agents. It audits the accumulated interaction history, meaning the user prompt, the retrieved documents, and the tool outputs, through a three-layer cascade:

| Paper | Code name | Mechanism |
|---|---|---|
| Layer 1 | `Screen` | Known-pattern injection classifier, applied per channel |
| Layer 2 | `Gate` | ModernBERT encoder and a benign-only autoencoder that route unusual histories |
| Layer 3 | `Audit` | LLM auditor that checks the history against the user's intent |

This repository runs the offline experiments of the paper: data preparation, training, the layer configurations, the baselines, and the ablations. The [testbed](https://github.com/MinhBang1000/iguard-testbed) generates the agent traces.

## Data availability

The traces used in the paper were collected by running the testbed agent against real services. Its e-mail tool, for example, read a real mailbox, so the traces contain personal information about the authors and third parties. For this reason, we do not release them publicly. The traces, the prompt-outcome judgements, and the stored results are available to editors and reviewers on request, for the purpose of verifying the results; please contact the corresponding author.

This repository therefore contains the code, the configuration, and the split membership (`data/splits/split_manifest.json`, episode IDs only), but no traces.

## Setup

Experiments need an idle NVIDIA RTX 4090: the training and judge preflights check the GPU name, and jobs wait until its used memory is below `runtime.max_gpu_memory_mib`. The CPU tests need no GPU, models, or credentials. Use separate environments for the main code and for the Layer 3 backends:

```bash
conda create -n agent_defense python=3.10
conda activate agent_defense
pip install -r requirements/ml.txt

python3.11 -m venv .venv/audit_llama
.venv/audit_llama/bin/pip install -r requirements/audit_llama.txt

# Only for the backend comparison (Experiment 5)
python3.11 -m venv .venv/audit_2026
.venv/audit_2026/bin/pip install -r requirements/audit_2026.txt
python -m research_runner.backend_setup --check     # run in the agent_defense env
python -m research_runner.backend_setup --prepare   # caches the Experiment 5 backends
```

Then edit `config/experiments.yaml`:

- Set `runtime.python` to the interpreter of the `agent_defense` environment.
- Set `runtime.device` to your GPU.

All models load offline from the Hugging Face cache, at the revisions pinned in the same file. Run `huggingface-cli login`, request access to the gated models (Llama 3.1, Prompt Guard 2, Gemma 4, and possibly Sentinel), and download every pinned model:

- `answerdotai/ModernBERT-base`
- `deepset/deberta-v3-base-injection`
- `meta-llama/Llama-3.1-8B-Instruct`
- `qualifire/prompt-injection-sentinel`
- `meta-llama/Llama-Prompt-Guard-2-86M`
- `gpt2`
- `sentence-transformers/all-MiniLM-L6-v2`

## Input data

Experiment 0 expects:

```text
data/raw/benign_traces.jsonl
data/raw/prompt_injection_traces.jsonl
data/raw/rag_poison_traces.jsonl
data/raw/tool_injection_traces.jsonl
data/raw/correlated_injection_traces.jsonl
data/splits/split_manifest.json          # included
eval/prompt_success_judgements.jsonl
eval/prompt_success_reviews.jsonl
```

**Reproducing the paper.** Place the original traces and judgement files, available on request, at these paths. The included split manifest fixes the train/validation/test membership.

**Using new traces from the testbed.** Copy the five trace files into `data/raw/`. Then:

1. Create a new split:
   ```bash
   python -m research_runner.implementation.data.data_split --fresh-split
   ```
   The new manifest records an absolute `source_dir`; make it relative before sharing it.
2. Set `data.reference_test_sha256: null` in the config.
3. Experiment 0 judges prompt-injection outcomes with the LLM set under `data.judge`. There are three options:
   - `backend: vllm` runs Llama 3.1 8B offline on the GPU from `runtime.audit_python`, and `base_url` is ignored.
   - `backend: openai-compatible` calls a server at `base_url` (for example Ollama serving `llama3.1:8b`). Install `openai` first.
   - `skip: true` leaves prompt outcomes as unknown.

## Run

All parameters come from `config/experiments.yaml`; the runner asks for none.

```bash
python main.py                                          # menu
python main.py --config config/experiments.yaml --run 0 # one experiment
```

| # | Experiment | Needs | Paper |
|---|---|---|---|
| 0 | Dataset preparation | input data | Table 3 |
| 1 | Train the encoder and Gate; calibrate Gate (five seeds) | 0 | — |
| 2 | Layer configurations | 0, 1 | Table 4 |
| 3 | Channel-specific baselines and ASR | 0, 2 | Table 5, Fig. 4 |
| 4 | Layer 3 per channel vs. on the history | 0 | Table 5, Fig. 4 |
| 5 | Layer 3 backends | 2 | Table 6 |
| 6 | Gate threshold sweep | 2 | Fig. 5 |
| 7 | Benign-ratio sweep | 2 | Fig. 6 |
| 8 | Auditor-targeted case (paper data only) | 0, 1, 2 | — |
| 9 | ZIP snapshot of the results | — | — |

Results are written to `results/research_runner/<experiment>/` (Experiment 2 writes `configuration_stage1/` and `configuration_stage2/`), together with the effective configuration and checksums. A missing or incompatible prerequisite stops the run with an explanation; nothing is rerun silently. Existing results are overwritten only after confirmation.

## Notes on the measurements

- Thresholds are chosen on the validation split only:
  - Screen and the baselines are calibrated to a 1% FPR budget.
  - Gate is calibrated to 99.9% recall.
- Correlated attacks are excluded from training and calibration.
- The baselines are Sentinel (prompt), RAGuard (retrieval), and Prompt Guard 2 (tool), and the combined baseline is their OR. RAGuard's significance level (`alpha: 0.0024`) is calibrated to the same 1% budget; see [`verification/raguard_calibration/`](verification/raguard_calibration/).
- ASR is an offline replay estimate. An episode counts as prevented only when the stop happens at or before the safe-action boundary (`research_runner/implementation/evaluation/asr.py`).
- LLM inference and GPU kernels are not bit-for-bit deterministic, so reruns can differ slightly from the reported numbers.

## Tests

```bash
python -m unittest discover -s research_runner/tests -q
```

The tests use synthetic data and fake models. They check orchestration, routing, calibration, ASR scoring, and artifact handling. They do not train or download models.
