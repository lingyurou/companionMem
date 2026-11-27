#!/usr/bin/env python3
"""端点体检：确认 lmdeploy 起来了、模型名对、上下文不被截断。

用法：
  python check_endpoint.py --base-url http://127.0.0.1:8000/v1
  python check_endpoint.py --base-url http://127.0.0.1:8000/v1 --data v0.2/dev.jsonl

做的事：
  1. GET /v1/models，打印服务端真实模型名（--model 留空时自动取第一个）
  2. 用 c7（20 段会话全量拼接）跑一条探针，报告上下文字符数、耗时、原始输出
  3. 用 c5（神谕记忆）跑同一条，确认引用行能被模型抄回来
如果 /v1/models 通了但推理报 context 超限，说明 session-len 小于 c7 需要的长度。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cm_common import load_dialogues, parse_output, score_probe  # noqa: E402
from run_baselines import CONFIGS, OpenAIBackend, _sources  # noqa: E402
from cm_common import build_messages  # noqa: E402


def list_models(base: str, key: str) -> list[str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(f"{base.rstrip('/')}/models",
                                 headers={"Authorization": f"Bearer {key}"})
    with opener.open(req, timeout=15) as r:
        data = json.loads(r.read())
    return [m.get("id") for m in data.get("data", [])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="", help="留空则自动取 /v1/models 第一个")
    ap.add_argument("--data", default="v0.2/dev.jsonl")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    base = args.base_url
    try:
        ids = list_models(base, "EMPTY")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] {base}/models 不可达：{type(e).__name__}: {e}")
        print("       先确认服务已启动：bash serve_lmdeploy.sh")
        raise SystemExit(1)
    print(f"[OK] {base} 在线，模型：{ids}")
    model = args.model or (ids[0] if ids else "")
    if not model:
        raise SystemExit("[FAIL] 服务端没有模型")

    dlgs = load_dialogues(args.data)
    dlg = dlgs[0]
    probe = next(p for p in dlg["probes"] if p.get("support_memory_ids"))
    be = OpenAIBackend(base, model, max_new_tokens=args.max_new_tokens)

    for cfg in ("c7", "c5"):
        ctx = CONFIGS[cfg](dlg, probe)
        msgs = build_messages(dlg, probe, ctx)
        t0 = time.time()
        raw = be.generate([msgs])[0]
        dt = time.time() - t0
        pred, ev = parse_output(raw)
        sc = score_probe(probe, pred, ev, _sources(dlg, cfg))
        print(f"\n--- {cfg}  ctx={len(ctx or '')} chars  用时 {dt:.1f}s")
        print("    Q:", probe["question"])
        print("    gold:", probe["answer"])
        print("    raw:", raw.strip().replace("\n", " | ")[:300])
        print(f"    correct={sc['correct']}  ev_real={sc['ev_real']}  "
              f"ev_supports={sc['ev_supports']}  abstained={sc['abstained']}")
    print("\n体检完成。c7 若报 context 超限或正确率异常低，先加大 --session-len。")


if __name__ == "__main__":
    main()
