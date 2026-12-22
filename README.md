# CompanionMem — a controllable benchmark for long-term memory in companion dialogue systems

CompanionMem measures whether a dialogue model can *retrieve*, *ground*, and *abstain on* facts that
were stated in earlier sessions. Unlike naturalistic long-memory corpora, every probe ships with the
exact memory entries that answer it, so the same generator, the same probes, and the same prompts can
be scored under an oracle condition and under a retrieval condition. That is what turns a score into
an attribution: the difference between the two is the cost of retrieving the wrong three lines.

This repository accompanies the manuscript *"Retrieval, Not Capacity: A Controlled Study of
Long-Term Memory and Grounding in Companion Dialogue Agents"* (submitted to *Information Sciences*).
The benchmark is the instrument; the paper's claims are about the retrieval-capacity trade-off it
measures. It contains the generator, the validator, the evaluation harness, the released dataset,
every prediction record behind the reported numbers, and the figure sources.

## Contents

| Path | What it is |
| --- | --- |
| `build_companionmem.py` | Deterministic generator (slot banks → dialogues → probes) |
| `validate_companionmem.py` | Ten mechanical validation gates |
| `v0.3/` | Released dataset: `train.jsonl` (49 dialogues), `dev.jsonl` (12), `test.jsonl` (12), plus `validation_report.json` and `stats.json` |
| `v0.3/longmemeval_format.jsonl` | The same probes flattened into LongMemEval's record shape, so existing LongMemEval harnesses run unchanged |
| `harness/run_baselines.py` | Runs the five context configurations against any OpenAI-compatible endpoint |
| `harness/score_predictions.py` | Rule scorer (exact / contains against gold, `stripped` evaluator, abstention) |
| `harness/paired_stats.py` | Paired bootstrap CIs for c5−c2, c7−c5, c2−c0 |
| `harness/dense_retrieval_eval.py` | Retrieval-side comparison, BM25 vs BGE-M3 (no LLM needed) |
| `harness/c3_full_eval.py` | Dense configuration (c3) end to end: BGE-M3 top-3 sessions → answer |
| `harness/c3_pair_analysis.py` | Probe-level c2 vs c3 pairing, McNemar, per-type breakdown |
| `harness/llm_judge.py` | Blind LLM-as-judge audit of the rule scorer |
| `runs/` | Every prediction record used in the paper, with per-probe scores |
| `figures/` | Figure sources (PDF vector + PNG preview) |

## Dataset at a glance (v0.3)

- 73 dialogues, split 49 / 12 / 12 (train / dev / test), fixed seed `20261127`
- Each dialogue: 20 sessions × 25 turns (500 turns, ≈22.5k characters, ≈5.6k tokens)
- Each dialogue: 16 typed memory entries `{memory_id, text, session_id, layer, kind, status, supersedes}`
- Each dialogue: 12 probes across six capabilities — `single-session-user`, `multi-session`,
  `temporal-reasoning`, `knowledge-update`, `single-session-preference`, `abstention`
- 876 probes in total; abstention probes are absent-by-construction (the queried fact occurs nowhere
  in the dialogue) yet sit next to semantically similar fillers
- Every probe carries `support_memory_ids` (the entries that answer it), `evidence_session_ids`,
  `answer_aliases`, and — for knowledge-update probes — a `stale_answer`

The five context configurations isolate retrieval and nothing else: **c0** no memory, **c1** last
three sessions verbatim, **c2** BM25 top-3 sessions, **c5** oracle memory (exactly the gold support
entries), **c7** full immersion (all 20 sessions). A sixth, **c3**, replaces BM25 with BGE-M3 dense
ranking at the same top-3 session budget.

## Quick start

Validation runs offline and needs nothing but Python 3:

```bash
python3 validate_companionmem.py --dir v0.3
```

The released `v0.3/validation_report.json` reports zero errors across all ten gates.

To regenerate data (the seed and size reproduce the released split sizes):

```bash
python3 build_companionmem.py --n 73 --seed 20261127 --out v0.3_regen --export-longmemeval
```

To run the models, point the harness at any OpenAI-compatible chat endpoint. For a local
tensor-parallel server, `harness/serve_lmdeploy.sh` is the exact invocation used in the paper
(LMDeploy, 2×V100-32GB, session length 12,288):

```bash
python3 harness/run_baselines.py \
    --backend openai --base-url http://127.0.0.1:8000/v1 --model auto \
    --data v0.3/dev.jsonl --configs c0,c1,c2,c5,c7 --workers 4 \
    --out runs/my_dev.jsonl

python3 harness/score_predictions.py --runs runs/my_dev.jsonl --json-out runs/my_dev.score.json
python3 harness/paired_stats.py runs/my_dev.jsonl
```

`run_baselines.py --help` lists the remaining flags (`--temperature`, `--max-tokens`, `--limit`).

## Recomputing the paper's numbers without any inference

Because every prediction record is shipped, the statistics reproduce offline. For example, the
paired c5−c2 and c7−c5 differences for the two evaluated models:

```bash
python3 harness/paired_stats.py runs/v03_dev_qwen25_32b_awq.jsonl runs/v03_test_qwen25_32b_awq.jsonl
python3 harness/paired_stats.py runs/v03_dev_deepseek_v4_flash.jsonl runs/v03_test_deepseek_v4_flash.jsonl
```

The dense-retrieval comparison (Table B1 in Appendix B of the manuscript) needs only the embedding model:

```bash
python3 harness/dense_retrieval_eval.py     # writes runs/b1_dense_retrieval_eval.jsonl
```

`c3_full_eval.py` and `c3_pair_analysis.py` reproduce the end-to-end dense results; they require
BGE-M3 (`BAAI/bge-m3`) and a running chat endpoint.

## What is in `runs/`

| File | Rows | Content |
| --- | --- | --- |
| `v03_dev_*.jsonl`, `v03_test_*.jsonl` | 720 each | v0.3, five configurations: 14B, 32B, DeepSeek |
| `v03_c3_*.jsonl` | 288 each | Dense configuration, answerable probes only |
| `dev_*.jsonl`, `test_*.jsonl` | 240 each | v0.2 replication cohort, five configurations |
| `llm_judge.jsonl` | 1,133 | Blind judge audit of every non-abstaining prediction |
| `llm_judge_disagreements.jsonl` | 14 | The complete disagreement ledger |
| `b1_dense_retrieval_eval.jsonl` | 240 | Retrieval-side BM25 vs BGE-M3 comparison |

5,856 model inferences in total (4,320 on v0.3 for three models, 960 on the v0.2 replication
cohort for two models, 576 on the c3 dense configuration), plus 1,133 judge audits. Records are one JSON object per line and
carry `dialogue_id`, `probe_id`, `config`, `model`, `question`, `gold`, `prediction`, `correct`.

## Environment

Python 3.10. The core scripts use only the standard library; `run_baselines.py`, `c3_full_eval.py`,
and `dense_retrieval_eval.py` additionally need an HTTP client and, for the dense components,
`FlagEmbedding` or `sentence-transformers` with `BAAI/bge-m3`. Models used in the paper:
Qwen2.5-14B-Instruct-AWQ (local, LMDeploy, tensor parallel 1, one V100-32GB), Qwen2.5-32B-Instruct-AWQ
(local, LMDeploy, tensor parallel 2) and DeepSeek-V4-Flash (hosted, OpenAI-compatible).
Decoding: temperature 0, max 512 new tokens.

Filler turns are drawn from PersonaChat-style chit-chat and DailyDialog-derived service exchanges;
those source corpora are not redistributed here, only the generated dialogues that embed them.

## Licence and citation

Code: MIT. Dataset (`v0.3/`): CC BY 4.0. These are the conventional defaults for benchmark releases;
change them if your institution requires otherwise.

```bibtex
@misc{companionmem2026,
  title  = {Retrieval, Not Capacity: A Controlled Study of Long-Term Memory and Grounding
            in Companion Dialogue Agents},
  author = {Guo, Jian and Cheng, Qianqian},
  year   = {2026},
  note   = {Benchmark, generator, validator and harness: CompanionMem v0.3}
}
```

## Contact

Corresponding author: Qianqian Cheng, nn_mormon@163.com.
