#!/usr/bin/env python3
"""kelu 中转端点冒烟：c5 / c7 各一条，确认格式合规与延迟。key 从环境变量 KELU_KEY 读。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cm_common import build_messages, load_dialogues, parse_output, score_probe
from run_baselines import CONFIGS, OpenAIBackend, _sources

base = os.environ.get("KELU_BASE", "https://ai.kelu.org/v1")
model = os.environ.get("KELU_MODEL", "deepseek-v4-flash")
key = os.environ["KELU_KEY"]

be = OpenAIBackend(base, model, api_key=key, max_new_tokens=512)
d = load_dialogues("../v0.2/dev.jsonl")[0]
probe = next(p for p in d["probes"] if p.get("support_memory_ids"))
for cfg in ("c5", "c7"):
    ctx = CONFIGS[cfg](d, probe)
    t0 = time.time()
    raw = be.generate([build_messages(d, probe, ctx)])[0]
    pred, ev = parse_output(raw)
    sc = score_probe(probe, pred, ev, _sources(d, cfg))
    print(f"--- {cfg}  {time.time() - t0:.1f}s  ctx={len(ctx or '')}")
    print("Q:", probe["question"], "| gold:", probe["answer"])
    print("raw:", raw.strip().replace("\n", " | ")[:220])
    print("correct:", sc["correct"], "ev_real:", sc["ev_real"], "abstained:", sc["abstained"])
