#!/usr/bin/env python3
"""CompanionMem 基线推理：同一套探针 + 不同上下文装配。

配置（对应《研究方案》8 配置矩阵的前几格）：
  c0      无记忆：只给角色设定
  c1      近因窗口：只给最近 k 个会话（默认 3）
  c2      BM25 检索：按问题检索 top-k 会话
  c5      记忆表神谕：只给探针 support_memory_ids 对应的记忆原文（检索上界）
  c7      全量拼接：20 个会话全部给出（长上下文上界）

用法：
  python run_baselines.py --data v0.1/dev.jsonl --configs c0,c7 \
      --backend hf --model /home/dx521a/models/Qwen2.5-7B-Instruct --out runs/dev_c0c7.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cm_common import (build_messages, load_dialogues, parse_output,
                       render_history, render_session_text, score_probe)

# ---------------------------------------------------------------- BM25
_TOKEN = re.compile(r"[a-z0-9']+")


def tok(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [tok(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(len(d) for d in self.docs) / max(1, len(self.docs))
        self.freq: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for d in self.docs:
            f: dict[str, int] = {}
            for w in d:
                f[w] = f.get(w, 0) + 1
            self.freq.append(f)
            for w in f:
                df[w] = df.get(w, 0) + 1
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tok(query)
        out = []
        for i, f in enumerate(self.freq):
            dl = len(self.docs[i]) or 1
            s = 0.0
            for w in q:
                if w not in f:
                    continue
                tf = f[w]
                s += self.idf.get(w, 0.0) * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out


# ---------------------------------------------------------------- 上下文配置
_SRC_CACHE: dict[str, dict[str, str]] = {}


def _sources(dlg: dict, config: str) -> dict[str, str]:
    """引用行的"真实出处"：c5 的上下文是记忆笔记，其余配置是会话原文。"""
    key = f"{dlg['dialogue_id']}::{ 'mem' if config == 'c5' else 'sess'}"
    if key not in _SRC_CACHE:
        if config == "c5":
            _SRC_CACHE[key] = {m["memory_id"]: m["text"] for m in dlg["memory_store"]}
        else:
            _SRC_CACHE[key] = {s["session_id"]: render_session_text(s)
                               for s in dlg["sessions"]}
    return _SRC_CACHE[key]


def ctx_c0(dlg, probe, **kw):
    return None


def ctx_c1(dlg, probe, k=3, **kw):
    return render_history(dlg, dlg["sessions"][-k:])


def ctx_c2(dlg, probe, k=3, **kw):
    docs = [s["date"] + "\n" + "\n".join(t["content"] for t in s["turns"])
            for s in dlg["sessions"]]
    sc = BM25(docs).scores(probe["question"])
    order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
    return render_history(dlg, [dlg["sessions"][i] for i in sorted(order)])


def ctx_c5(dlg, probe, **kw):
    ids = set(probe.get("support_memory_ids") or [])
    if not ids:
        return None
    units = [m for m in dlg["memory_store"] if m["memory_id"] in ids]
    lines = [f"[{m['memory_id']} | {m['session_id']}] {m['text']}" for m in units]
    return "Notes you wrote down about the user:\n" + "\n".join(lines)


def ctx_c7(dlg, probe, **kw):
    return render_history(dlg)


CONFIGS = {"c0": ctx_c0, "c1": ctx_c1, "c2": ctx_c2, "c5": ctx_c5, "c7": ctx_c7}


# ---------------------------------------------------------------- 后端
class HFBackend:
    name_fmt = "hf:{model}"

    def __init__(self, model: str, dtype: str = "float16", max_new_tokens: int = 24,
                 max_len: int = 12288):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        attn = "sdpa"
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=getattr(torch, dtype), device_map="cuda:0",
            attn_implementation=attn, trust_remote_code=True).eval()

    def generate(self, batch: list[list[dict]]) -> list[str]:
        torch = self.torch
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                   for m in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_len).to("cuda:0")
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                     do_sample=False, temperature=None, top_p=None,
                                     top_k=None, pad_token_id=self.tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return self.tok.batch_decode(gen, skip_special_tokens=True)


class OpenAIBackend:
    """OpenAI 兼容端点（vLLM / lmdeploy / ollama / 云端 API）。

    用 urllib 而不是 requests：本机 python 没装 requests，少一个依赖少一个环境变量坑。
    显式禁用代理——系统里配了 http_proxy，会把 127.0.0.1 的请求也转发出去。
    """
    name_fmt = "openai:{model}"

    def __init__(self, base_url: str, model: str, max_new_tokens: int = 24,
                 api_key: str = "EMPTY", temperature: float = 0.0):
        import urllib.error
        import urllib.request
        self.urllib = urllib.request
        self.urlerror = urllib.error          # urllib.request 不 re-export error 子模块
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}))          # 强制不走代理
        self.base = base_url.rstrip("/")
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.key = api_key
        self.temp = temperature

    def _post(self, msgs: list[dict], retries: int = 4) -> str:
        payload = json.dumps({"model": self.model, "messages": msgs,
                              "max_tokens": self.max_new_tokens,
                              "temperature": self.temp}).encode()
        req = self.urllib.Request(
            f"{self.base}/chat/completions", data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.key}"})
        # 中转站偶发 429/5xx：指数退避重试，避免一次抖动废掉整轮 240 次推理
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                with self.opener.open(req, timeout=600) as r:
                    data = json.loads(r.read())
                break
            except self.urlerror.HTTPError as e:
                last_err = e
                if e.code < 500 and e.code != 429:
                    raise
                time.sleep(2 ** attempt * 2)
        else:
            raise RuntimeError(f"重试 {retries} 次仍失败: {last_err}")
        msg = data["choices"][0]["message"]
        # 推理模型（deepseek-v4 等）在小 max_tokens 下会把预算花在 reasoning 上，
        # content 返回空/None——兜底取 reasoning 字段，保底不让解析崩掉。
        text = msg.get("content") or ""
        if not text.strip():
            text = msg.get("reasoning") or msg.get("reasoning_content") or ""
        return text

    def generate(self, batch: list[list[dict]]) -> list[str]:
        return [self._post(m) for m in batch]


def _auto_model(base_url: str, key: str = "EMPTY") -> str:
    """从 /v1/models 取服务端模型名——lmdeploy 没设 --model-name 时会报完整路径名。"""
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(f"{base_url.rstrip('/')}/models",
                                 headers={"Authorization": f"Bearer {key}"})
    with opener.open(req, timeout=15) as r:
        data = json.loads(r.read())
    ids = [m.get("id") for m in data.get("data", [])]
    if not ids:
        raise SystemExit(f"{base_url} 没有可用模型")
    return ids[0]


def _gen(backend, msgs: list[list[dict]], workers: int) -> list[str]:
    """单条并发。lmdeploy 的 api_server 自带连续批处理，多发几个请求比堆一个大 batch 快。"""
    if workers <= 1 or len(msgs) == 1:
        return backend.generate(msgs)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda m: backend.generate([m])[0], msgs))


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="v0.1/dev.jsonl")
    ap.add_argument("--configs", default="c0,c7")
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf")
    ap.add_argument("--model", default="/home/dx521a/models/Qwen2.5-7B-Instruct",
                    help="hf 后端填权重路径；openai 后端填服务端模型名，auto=自动探测")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1,
                    help="openai 后端的并发请求数；hf 后端忽略（V100 上 4 已能打满）")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条探针，用于冒烟")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dialogues = load_dialogues(args.data)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in CONFIGS:
            raise SystemExit(f"未知配置 {c}，可选 {list(CONFIGS)}")

    jobs = []
    for dlg in dialogues:
        for probe in dlg["probes"]:
            for c in configs:
                jobs.append((dlg, probe, c))
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"对话 {len(dialogues)} 段 × 配置 {configs} → {len(jobs)} 次推理")

    if args.backend == "hf":
        backend = HFBackend(args.model, max_new_tokens=args.max_new_tokens)
        tag = f"hf:{os.path.basename(args.model)}"
    else:
        model = args.model if args.model not in ("", "auto") else _auto_model(args.base_url)
        backend = OpenAIBackend(args.base_url, model,
                                api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
                                max_new_tokens=args.max_new_tokens)
        tag = f"openai:{model}"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    t0 = time.time()
    n_done = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for i in range(0, len(jobs), args.batch_size):
            chunk = jobs[i: i + args.batch_size]
            msgs = []
            ctx_chars = []
            for dlg, probe, c in chunk:
                ctx = CONFIGS[c](dlg, probe)
                ctx_chars.append(len(ctx or ""))
                msgs.append(build_messages(dlg, probe, ctx))
            preds = _gen(backend, msgs, args.workers)
            for (dlg, probe, c), raw, nch in zip(chunk, preds, ctx_chars):
                pred, ev = parse_output(raw)
                sources = _sources(dlg, c)
                sc = score_probe(probe, pred, ev, sources)
                f.write(json.dumps({
                    "dialogue_id": dlg["dialogue_id"], "probe_id": probe["probe_id"],
                    "question_type": probe["question_type"], "config": c,
                    "question": probe["question"], "gold": probe["answer"],
                    "stale_answer": probe.get("stale_answer"),
                    "abstention": probe["abstention"],
                    "pred": pred, "evidence": ev, "raw": raw.strip(),
                    "context_chars": nch,
                    "correct": sc["correct"], "stale": sc["stale"],
                    "abstained": sc["abstained"], "reason": sc["reason"],
                    "ev_quoted": sc["ev_quoted"], "ev_real": sc["ev_real"],
                    "ev_supports": sc["ev_supports"],
                    "model": tag,
                }, ensure_ascii=False) + "\n")
            n_done += len(chunk)
            el = time.time() - t0
            print(f"  {n_done}/{len(jobs)}  {el:.0f}s  ({n_done / max(el, 1e-9):.2f} 条/s)",
                  flush=True)
    print(f"完成 → {args.out}，用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
