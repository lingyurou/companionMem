#!/usr/bin/env python3
"""B1 续: c3 = BGE-M3 dense retrieval top-3 sessions → full answer accuracy.

Companion 的 B1 检索侧已证明 BGE-M3 的 Recall@3 比 BM25 高 +12.0 pp,
但检索命中不等于答案正确。本脚本把 dense top-3 会话装进与 c2 完全相同的
上下文模板, 用 deepseek-v4-flash 跑全量 288 探针 (dev+test), 得到 c3 的
答案准确率, 与现有 c2 (BM25) 结果做同模型配对比较。

key 只从 OPENAI_API_KEY 环境变量读取, 不落盘。

Usage:
  PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    OPENAI_API_KEY=... /home/dx521a/miniconda3/envs/moe_310/bin/python \
    c3_full_eval.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from run_baselines import BM25, OpenAIBackend, _gen  # noqa: E402
from cm_common import (build_messages, load_dialogues, parse_output,  # noqa: E402
                       render_history, render_session_text, score_probe)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

SNAPSHOT = (
    "/home/dx521a/.cache/huggingface/hub/models--BAAI--bge-m3/"
    "snapshots/5617a9f61b028005a4858fdac845db406aefb181"
)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BASE_URL = os.environ.get("C3_BASE_URL", "https://ai.kelu.org/v1")
MODEL = os.environ.get("C3_MODEL", "deepseek-v4-flash")
ENC_DEVICE = os.environ.get("C3_ENC_DEVICE", "").strip() or None


def mean_pooling(out, mask):
    tok = out.last_hidden_state
    m = mask.unsqueeze(-1).expand(tok.size()).float()
    return (tok * m).sum(1) / m.sum(1).clamp(min=1e-9)


class DenseEncoder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(SNAPSHOT)
        self.model = AutoModel.from_pretrained(SNAPSHOT).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts, is_query=False, batch_size=16, max_len=512):
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            if is_query:
                chunk = [QUERY_PREFIX + t for t in chunk]
            enc = self.tok(chunk, padding=True, truncation=True,
                           max_length=max_len, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            vec = mean_pooling(self.model(**enc), enc["attention_mask"])
            vec = torch.nn.functional.normalize(vec, p=2, dim=1)
            out.append(vec.cpu())
        return torch.cat(out, dim=0)


def session_texts(dlg):
    return [s["date"] + "\n" + "\n".join(t["content"] for t in s["turns"])
            for s in dlg["sessions"]]


def sources_of(dlg):
    """c3 的 EVIDENCE 引用出处是会话原文, 与 c2/c0/c1/c7 同 (只有 c5 用记忆表)。"""
    return {s["session_id"]: render_session_text(s) for s in dlg["sessions"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="v03_c3_deepseek_v4_flash.jsonl")
    args = ap.parse_args()

    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise SystemExit("OPENAI_API_KEY 未设置")

    dialogues = (load_dialogues(str(ROOT / "v0.3" / "dev.jsonl")) +
                 load_dialogues(str(ROOT / "v0.3" / "test.jsonl")))
    print(f"dialogues={len(dialogues)}", flush=True)

    encoder = DenseEncoder(device=ENC_DEVICE)
    print(f"BGE-M3 loaded on {encoder.device}", flush=True)

    # 每段对话的会话向量预计算一次, 全探针共享。
    sess_emb = {}
    b25_by_dlg = {}
    for dlg in dialogues:
        did = dlg["dialogue_id"]
        sess_emb[did] = encoder.encode(session_texts(dlg))
        b25_by_dlg[did] = BM25(session_texts(dlg))

    backend = OpenAIBackend(BASE_URL, MODEL, api_key=key,
                            max_new_tokens=args.max_new_tokens, temperature=0.0)

    jobs = []
    for dlg in dialogues:
        did = dlg["dialogue_id"]
        sid_by_idx = [s["session_id"] for s in dlg["sessions"]]
        sims_all = {}
        b25_all = {}
        for probe in dlg["probes"]:
            qv = encoder.encode([probe["question"]], is_query=True)
            sims = (sess_emb[did] @ qv.T).squeeze(1).tolist()
            dense_order = sorted(range(len(sims)), key=lambda i: -sims[i])[:3]
            b25_sc = b25_by_dlg[did].scores(probe["question"])
            bm25_order = sorted(range(len(b25_sc)), key=lambda i: -b25_sc[i])[:3]
            jobs.append((dlg, probe, dense_order, bm25_order, sid_by_idx))
        _ = sims_all, b25_all  # 仅为可读性占位, 无实际使用

    if args.limit:
        jobs = jobs[:args.limit]
    print(f"jobs={len(jobs)} (c3, {MODEL})", flush=True)

    t0 = time.time()
    n_done = 0
    out_path = ROOT / "runs" / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(0, len(jobs), args.batch_size):
            chunk = jobs[i:i + args.batch_size]
            msgs, ctx_chars, dense_top3, bm25_top3 = [], [], [], []
            for dlg, probe, dense_order, bm25_order, sid_by_idx in chunk:
                ctx = render_history(dlg, [dlg["sessions"][j] for j in sorted(dense_order)])
                ctx_chars.append(len(ctx))
                msgs.append(build_messages(dlg, probe, ctx))
                dense_top3.append([sid_by_idx[j] for j in dense_order])
                bm25_top3.append([sid_by_idx[j] for j in bm25_order])
            preds = _gen(backend, msgs, args.workers)
            for (dlg, probe, dense_order, bm25_order, sid_by_idx), raw, nch, d3, b3 in zip(
                    chunk, preds, ctx_chars, dense_top3, bm25_top3):
                pred, ev = parse_output(raw)
                sc = score_probe(probe, pred, ev, sources_of(dlg))
                mem_by_id = {m["memory_id"]: m for m in dlg["memory_store"]}
                gold_sess = {mem_by_id[m]["session_id"] for m in
                             (probe.get("support_memory_ids") or []) if m in mem_by_id}
                f.write(json.dumps({
                    "dialogue_id": dlg["dialogue_id"], "probe_id": probe["probe_id"],
                    "question_type": probe["question_type"], "config": "c3",
                    "question": probe["question"], "gold": probe["answer"],
                    "stale_answer": probe.get("stale_answer"),
                    "abstention": probe["abstention"],
                    "pred": pred, "evidence": ev, "raw": raw.strip(),
                    "context_chars": nch,
                    "correct": sc["correct"], "stale": sc["stale"],
                    "abstained": sc["abstained"], "reason": sc["reason"],
                    "ev_quoted": sc["ev_quoted"], "ev_real": sc["ev_real"],
                    "ev_supports": sc["ev_supports"],
                    "gold_sessions": sorted(gold_sess),
                    "dense_top3": d3, "bm25_top3": b3,
                    "dense_hit": bool(gold_sess and gold_sess.issubset(set(d3))),
                    "bm25_hit": bool(gold_sess and gold_sess.issubset(set(b3))),
                    "model": f"openai:{MODEL}",
                }, ensure_ascii=False) + "\n")
            n_done += len(chunk)
            el = time.time() - t0
            print(f"  {n_done}/{len(jobs)}  {el:.0f}s  ({n_done / max(el, 1e-9):.2f} 条/s)",
                  flush=True)
    print(f"完成 → {out_path}，用时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
