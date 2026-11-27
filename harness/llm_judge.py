#!/usr/bin/env python3
"""LLM judge 交叉验证：用 kelu DS-v4 对规则打分的预测重判，算一致率与 Cohen's kappa。

只判 c2/c5/c7 中模型实际作答（非弃答）的预测；弃答的规则判定是确定性的，无需 judge。
判定口径：语义等价即正确（大小写、同义表述、包含关系），与规则打分的 exact/contains 互补。
"""
import json, os, re, sys, time, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

BASE = "https://ai.kelu.org/v1"
MODEL = "deepseek-v4-flash"
KEY = os.environ["KELU_KEY"]
RUNS = Path("../runs")
FILES = [
    "v03_dev_qwen25_32b_awq.jsonl",
    "v03_test_qwen25_32b_awq.jsonl",
    "v03_dev_deepseek_v4_flash.jsonl",
    "v03_test_deepseek_v4_flash.jsonl",
]
CONFIGS = ("c2", "c5", "c7")
OUT = RUNS / "llm_judge.jsonl"

PROMPT = """You are grading a dialogue-memory QA benchmark. Decide whether the PREDICTION is semantically correct for the QUESTION given the GOLD answer.

Rules:
- Correct if the prediction conveys the same fact as the gold answer (case, wording, or extra harmless detail differences are fine).
- Wrong if it names a different entity/value, contradicts the gold, or is vague/hedged ("maybe", "not sure").
- Judge ONLY the ANSWER part; ignore the EVIDENCE line.

QUESTION: {q}
GOLD: {g}
PREDICTION: {p}

Reply with exactly one line starting with "VERDICT:" followed by CORRECT or WRONG."""


def call_judge(q: str, g: str, p: str, tries: int = 5) -> str:
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT.format(q=q, g=g, p=p)}],
        "max_tokens": 2048, "temperature": 0.0,
    }).encode()
    last = None
    for i in range(tries):
        try:
            req = Request(f"{BASE}/chat/completions", data=payload, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
            with urlopen(req, timeout=180) as r:
                data = json.loads(r.read())
            msg = data["choices"][0]["message"]
            # 该端点思考字段叫 reasoning；reasoning 有时比 content 更早含结论，两级兜底
            text = ((msg.get("content") or "") + "\n" + (msg.get("reasoning") or "")).strip()
            m = re.search(r"VERDICT:\s*(CORRECT|WRONG)", text, re.I)
            if m:
                return m.group(1).upper()
            last = RuntimeError(f"unparsable: {text[:120]}")
        except (HTTPError, URLError, TimeoutError) as e:
            last = e
            time.sleep(2 ** i)
    raise RuntimeError(f"judge failed after {tries}: {last}")


def main() -> None:
    rows = []
    for fname in FILES:
        for line in open(RUNS / fname, encoding="utf-8"):
            r = json.loads(line)
            if r["config"] in CONFIGS and not r["abstained"]:
                rows.append(r)
    done = set()
    if OUT.exists():
        for line in open(OUT, encoding="utf-8"):
            j = json.loads(line)
            done.add((j["dialogue_id"], j["probe_id"], j["config"], j["model"]))
    todo = [r for r in rows if (r["dialogue_id"], r["probe_id"], r["config"], r["model"]) not in done]
    print(f"total answered c2/c5/c7: {len(rows)}, already judged: {len(done)}, to judge: {len(todo)}")

    lock, fout = threading.Lock(), open(OUT, "a", encoding="utf-8")

    def work(r: dict) -> None:
        verdict = call_judge(r["question"], r["gold"], r["pred"])
        rec = {k: r[k] for k in ("dialogue_id", "probe_id", "config", "model",
                                 "question", "gold", "pred", "correct")}
        rec["judge"] = verdict
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, _ in enumerate(ex.map(work, todo), 1):
            if i % 100 == 0:
                print(f"[{i}/{len(todo)}] {time.time()-t0:.0f}s", flush=True)
    fout.close()

    # ---- 汇总：一致率 + Cohen's kappa ----
    judged = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    rule_pos = sum(1 for j in judged if j["correct"])
    judge_pos = sum(1 for j in judged if j["judge"] == "CORRECT")
    both, only_rule, only_judge, neither = 0, 0, 0, 0
    for j in judged:
        rc, jc = j["correct"], j["judge"] == "CORRECT"
        if rc and jc: both += 1
        elif rc: only_rule += 1
        elif jc: only_judge += 1
        else: neither += 1
    n = len(judged)
    po = (both + neither) / n
    pe = ((both + only_rule) * (both + only_judge) + (only_judge + neither) * (only_rule + neither)) / n / n
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"\nn={n}  rule+judge={both}  rule-only={only_rule}  judge-only={only_judge}  neither={neither}")
    print(f"agreement={po:.3f}  kappa={kappa:.3f}")
    print(f"rule correct={rule_pos} ({rule_pos/n:.1%})  judge correct={judge_pos} ({judge_pos/n:.1%})")

    # 分歧清单（judge 与规则不一致的样本，存文件人工复核）
    dis = [j for j in judged if j["correct"] != (j["judge"] == "CORRECT")]
    with open(RUNS / "llm_judge_disagreements.jsonl", "w", encoding="utf-8") as f:
        for j in dis:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    by = Counter((j["config"], "rule_only" if j["correct"] else "judge_only") for j in dis)
    print("\ndisagreements by config:")
    for (cfg, kind), c in sorted(by.items()):
        print(f"  {cfg} {kind}: {c}")
    print(f"\nsaved {len(dis)} disagreements -> runs/llm_judge_disagreements.jsonl")


if __name__ == "__main__":
    main()
