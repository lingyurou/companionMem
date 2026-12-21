#!/usr/bin/env python3
"""B1: dense-retrieval (BGE-M3) vs BM25 for CompanionMem c2 context selection.

Offline, retrieval-side-only evaluation: no LLM inference is required.
Reports session-level Recall@3 against the probe's gold support sessions,
plus overlap between the two retrievers' top-3 selections.

Usage:
  PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 \
    /home/dx521a/miniconda3/envs/moe_310/bin/python dense_retrieval_eval.py
"""
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from run_baselines import BM25  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

SNAPSHOT = (
    "/home/dx521a/.cache/huggingface/hub/models--BAAI--bge-m3/"
    "snapshots/5617a9f61b028005a4858fdac845db406aefb181"
)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_data():
    dialogues = {}
    for split in ("dev", "test"):
        with open(ROOT / "v0.3" / f"{split}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                dialogues[row["dialogue_id"]] = (split, row)
    return dialogues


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


def main():
    dialogues = load_data()
    print(f"dialogues={len(dialogues)} device_check=ok", flush=True)

    encoder = DenseEncoder()
    print(f"model loaded on {encoder.device}", flush=True)

    # Precompute session embeddings per dialogue.
    sess_emb = {}
    for did, (split, dlg) in dialogues.items():
        sess_emb[did] = encoder.encode(session_texts(dlg))

    results = []
    for did, (split, dlg) in dialogues.items():
        docs = session_texts(dlg)
        b25 = BM25(docs)
        sid_by_idx = [s["session_id"] for s in dlg["sessions"]]
        mem_by_id = {m["memory_id"]: m for m in dlg["memory_store"]}
        for probe in dlg["probes"]:
            if probe.get("gold") == "NOT_MENTIONED" or probe.get("abstention"):
                continue
            gold_ids = set(probe.get("support_memory_ids") or [])
            gold_sessions = {mem_by_id[m]["session_id"] for m in gold_ids
                             if m in mem_by_id}
            if not gold_sessions:
                continue

            b25_scores = b25.scores(probe["question"])
            top_b25 = set(sid_by_idx[i] for i in
                          sorted(range(len(b25_scores)),
                                 key=lambda i: -b25_scores[i])[:3])

            qv = encoder.encode([probe["question"]], is_query=True)
            sims = (sess_emb[did] @ qv.T).squeeze(1).tolist()
            top_dense = set(sid_by_idx[i] for i in
                            sorted(range(len(sims)), key=lambda i: -sims[i])[:3])

            results.append({
                "dialogue_id": did, "split": split, "probe_id": probe["probe_id"],
                "question_type": probe.get("question_type"),
                "question": probe["question"],
                "gold_sessions": sorted(gold_sessions),
                "bm25_top3": sorted(top_b25), "dense_top3": sorted(top_dense),
                "bm25_hit": gold_sessions.issubset(top_b25),
                "dense_hit": gold_sessions.issubset(top_dense),
            })

    out = ROOT / "runs" / "b1_dense_retrieval_eval.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(results)
    bh = sum(r["bm25_hit"] for r in results)
    dh = sum(r["dense_hit"] for r in results)
    both = sum(r["bm25_hit"] and r["dense_hit"] for r in results)
    only_b = sum(r["bm25_hit"] and not r["dense_hit"] for r in results)
    only_d = sum(r["dense_hit"] and not r["bm25_hit"] for r in results)

    print("\n=== Session-level Recall@3 (all gold support sessions in top-3) ===")
    print(f"n answerable probes         : {n}")
    print(f"BM25    Recall@3            : {bh}/{n} = {bh/n:.1%}")
    print(f"BGE-M3  Recall@3            : {dh}/{n} = {dh/n:.1%}")
    print(f"both hit                    : {both}")
    print(f"BM25 only                   : {only_b}")
    print(f"dense only                  : {only_d}")
    print(f"mean top-3 Jaccard overlap  : "
          f"{sum(len(set(r['bm25_top3']) & set(r['dense_top3']))/3 for r in results)/n:.1%}")

    print("\n=== By probe type ===")
    by_type = {}
    for r in results:
        by_type.setdefault(r["question_type"], []).append(r)
    for t, rs in sorted(by_type.items()):
        b = sum(x["bm25_hit"] for x in rs)
        d = sum(x["dense_hit"] for x in rs)
        print(f"{t:30s} n={len(rs):3d}  BM25={b/len(rs):5.1%}  dense={d/len(rs):5.1%}")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
