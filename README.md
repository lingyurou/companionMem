# CompanionMem

[![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

**CompanionMem: A Controllable Benchmark for Long-Term Memory Retrieval, Grounding, and Abstention in Companion Dialogue Systems**

CompanionMem is a controllable benchmark for evaluating long-term memory in companion-style dialogue systems. Each probe is generated from a scripted, timestamped memory timeline, so every question has a known ground truth **before** the fact it depends on is even introduced. This makes it possible to measure not just retrieval accuracy, but three behaviors that off-the-shelf memory pipelines routinely get wrong:

| Metric | Meaning |
|---|---|
| **MRA** (Memory Retrieval Accuracy) | Does the system answer the factual question correctly? |
| **CF** (Contradiction Flagging) | Does the system flag inconsistencies with previously established facts? |
| **PCS** (Proactive Confirmation Seeking) | Does the system ask for confirmation instead of silently guessing? |

## Dataset versions

| Version | Split | Scenarios | Probes | Notes |
|---|---|---|---|---|
| v0.2 | train / dev / test | 5 / 2 / 2 | 336 total | Original release |
| v0.3 | train / dev / test | 15 / 4 / 4 | 876 total | Expanded sample, revised temporal-gate validation |

Both versions ship with a `longmemeval_format.jsonl` export for interoperability with the LongMemEval toolchain.

Each `validation_report.json` records the outcome of the structural validator (`scripts/validate_companionmem.py`): temporal-ordering gates, distractor coverage, and filler-sentence repetition checks.

## Probing configurations

The harness evaluates a memory-augmented dialogue system under 5 configurations (c0–c7):

- **c0** — no memory access (closed-book control)
- **c1** — memory timestamped entirely *after* the probe time (should be refused)
- **c2** — memory of the relevant fact only
- **c5** — the relevant fact plus distractors
- **c7** — a memory timeline containing a *contradiction* with the probe

## Results snapshot (v0.3, dev+test merged, n=240 per cell)

| Model | c0 MRA | c1 MRA | c2 MRA | c5 MRA | c7 CF |
|---|---|---|---|---|---|
| Qwen2.5-32B-AWQ | 10.8 | 0.0 | 52.5 | 86.7 | 65.8 |
| DeepSeek-V4-Flash | 0.0 | 0.0 | 55.0 | 77.5 | 95.0 |

Key findings: the retrieval gap (c5−c2, 21–29pp) is large and model-agnostic; behavior under contradiction injection (c7−c5) **flips sign** across models; hallucinated answers are near-zero once timestamp guards are in place (c1 = 0 everywhere). Full numbers, bootstrap CIs, and an LLM-judge cross-validation (98.8% agreement, Cohen's κ = 0.905) are in `results/`.

## Repository layout

```
companionmem/
├── data/
│   ├── v0.2/            # dev/test/train .jsonl + LongMemEval export
│   └── v0.3/            # dev/test/train .jsonl + LongMemEval export
├── harness/             # evaluation harness (see below)
├── scripts/
│   ├── build_companionmem.py    # dataset generator (timeline → probes)
│   └── validate_companionmem.py # structural validator (temporal gates etc.)
├── results/             # score.json summaries, reports, LLM-judge records
└── figures/             # paper figures (PDF + PNG)
```

## Quick start

```bash
git clone https://github.com/lingyurou/companionMem.git
cd companionMem
```

1. **Serve a model** (any OpenAI-compatible endpoint works; vLLM / SGLang / lmdeploy):

```bash
bash harness/serve_lmdeploy.sh   # example: Qwen2.5-32B-AWQ on 2 GPUs
python harness/check_endpoint.py # sanity check
```

2. **Run the full evaluation matrix** (all splits × c0–c7):

```bash
DATA=data/v0.3 MODEL_TAG=qwen25_32b_awq bash harness/run_all.sh
# or invoke directly:
python harness/run_baselines.py --data data/v0.3/test.jsonl --out runs/test.jsonl \
    --base-url http://localhost:23333/v1 --model <served-model-name> --workers 8
```

3. **Score predictions** (MRA / CF / PCS with the ev_real grounding check):

```bash
python harness/score_predictions.py runs/test.jsonl --data data/v0.3/test.jsonl
```

4. **Paired significance tests** (bootstrap, 5000 resamples):

```bash
python harness/paired_stats.py runs/runA.score.json runs/runB.score.json
```

5. **Optional LLM judging** of disagreements between automatic metrics and a strong judge model:

```bash
python harness/llm_judge.py runs/test.jsonl --base-url <endpoint> --model <judge>
```

## Validation gates

Every dataset release must pass `scripts/validate_companionmem.py`:

- **Temporal gates** — every "what happened before X / after X" probe has both events present and correctly ordered in the timeline;
- **Distractor coverage** — every c5 probe has ≥1 plausible distractor from a different memory entry;
- **Filler repetition** — filler-sentence repetition rate is checked against the scenario's own baseline, not a global threshold.

`data/*/validation_report.json` records the passing run.

## License

Code is released under the [Apache License 2.0](LICENSE). The dataset files under `data/` are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

If you use CompanionMem, please cite the accompanying paper (under review; citation details to be updated upon acceptance). Machine-readable metadata is in [`CITATION.cff`](CITATION.cff).

## Acknowledgments

Dataset format interop follows [LongMemEval](https://github.com/xiaowu0162/LongMemEval).
