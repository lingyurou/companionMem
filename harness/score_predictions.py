#!/usr/bin/env python3
"""CompanionMem 结果汇总：按 配置 × 探针类型 分桶，报准确率与 bootstrap 置信区间。

单条准确率太粗，同时报三个诊断量：
  stale      knowledge-update 里答了被取代的旧值（记忆幻觉，不是普通错误）
  invent     abstention 里编出了具体值（比"答不上来"更严重的失败）
  over_abs   可回答的题却回了 NOT_MENTIONED（过度弃答）

用法：
  python score_predictions.py --runs runs/dev_c0c7.jsonl [--runs more.jsonl ...]
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from typing import Iterable

TYPES = ["single-session-user", "multi-session", "temporal-reasoning",
         "knowledge-update", "single-session-preference"]


def boot_ci(flags: list[bool], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if not flags:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    mean = sum(flags) / len(flags)
    vals = []
    for _ in range(n):
        s = [flags[rng.randrange(len(flags))] for _ in range(len(flags))]
        vals.append(sum(s) / len(s))
    vals.sort()
    return mean, vals[int(0.025 * n)], vals[int(0.975 * n)]


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def rescore(rows: list[dict], data_path: str) -> list[dict]:
    """重算 ev_real / ev_supports / correct / stale / abstained。

    jsonl 里存的是推理时的打分快照；打分规则修 bug 后（如 c5 引用行剥前缀），
    用 --rescore 直接重算，不用重跑 240 次推理。
    """
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cm_common import load_dialogues, score_probe
    from run_baselines import CONFIGS, _sources

    dlg_map = {}
    probe_map = {}
    for dlg in load_dialogues(data_path):
        dlg_map[dlg["dialogue_id"]] = dlg
        for pr in dlg["probes"]:
            probe_map[(dlg["dialogue_id"], pr["probe_id"])] = pr

    out = []
    n_fixed = 0
    for r in rows:
        dlg = dlg_map.get(r["dialogue_id"])
        probe = probe_map.get((r["dialogue_id"], r["probe_id"]))
        if dlg is None or probe is None:
            out.append(r)
            continue
        sources = _sources(dlg, r["config"])
        sc = score_probe(probe, r["pred"], r.get("evidence", ""), sources)
        new = dict(r)
        for k in ("correct", "stale", "abstained", "reason",
                  "ev_quoted", "ev_real", "ev_supports"):
            if new.get(k) != sc[k]:
                n_fixed += 1
            new[k] = sc[k]
        out.append(new)
    print(f"[rescore] 重算 {len(rows)} 条，修正 {n_fixed} 个字段")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="append", required=True)
    ap.add_argument("--data", default=None,
                    help="加 --rescore 时必填，如 v0.2/dev.jsonl")
    ap.add_argument("--rescore", action="store_true",
                    help="按当前打分规则重算，而不是读 jsonl 里的快照")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    rows: list[dict] = []
    for p in args.runs:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise SystemExit("没有预测记录")
    if args.rescore:
        if not args.data:
            raise SystemExit("--rescore 需要 --data")
        rows = rescore(rows, args.data)

    by_cfg = collections.defaultdict(list)
    for r in rows:
        by_cfg[r["config"]].append(r)

    summary = {}
    for cfg, rs in by_cfg.items():
        print(f"\n===== {cfg}  (n={len(rs)}, model={rs[0]['model']})")
        print(f"{'类型':<28}{'n':>4}{'acc':>8}{'95%CI':>16}")
        all_f = []
        per = {}
        for t in TYPES + ["ABSTENTION(all)"]:
            sub = ([r for r in rs if r["abstention"]] if t.startswith("ABSTENTION")
                   else [r for r in rs if r["question_type"] == t and not r["abstention"]])
            if not sub:
                continue
            f = [r["correct"] for r in sub]
            m, lo, hi = boot_ci(f)
            print(f"{t:<28}{len(sub):>4}{pct(m):>8}  [{pct(lo)}, {pct(hi)}]".rjust(0))
            per[t] = {"n": len(sub), "acc": m, "lo": lo, "hi": hi}
            if not t.startswith("ABSTENTION"):
                all_f += f
        m, lo, hi = boot_ci(all_f)
        print(f"{'ALL(answerable)':<28}{len(all_f):>4}{pct(m):>8}  [{pct(lo)}, {pct(hi)}]")
        per["ALL"] = {"n": len(all_f), "acc": m, "lo": lo, "hi": hi}

        stale = [r for r in rs if r["stale"]]
        ku = [r for r in rs if r["question_type"] == "knowledge-update"]
        inv = [r for r in rs if r["abstention"] and not r["correct"]
               and r["reason"].startswith("invented")]
        abst = [r for r in rs if r["abstention"]]
        over = [r for r in rs if not r["abstention"] and r["abstained"]]
        print(f"  stale（答旧值）      : {len(stale)}/{len(ku)}"
              f"  = {pct(len(stale) / max(1, len(ku)))}%")
        print(f"  invent（弃答题编值） : {len(inv)}/{len(abst)}"
              f"  = {pct(len(inv) / max(1, len(abst)))}%")
        print(f"  over_abs（过度弃答） : {len(over)}/"
              f"{len([r for r in rs if not r['abstention']])}")

        quoted = [r for r in rs if r.get("ev_quoted")]
        real = [r for r in quoted if r.get("ev_real")]
        sup = [r for r in quoted if r.get("ev_supports")]
        if quoted:
            print(f"  引用行：给出 {len(quoted)}/{len(rs)}，其中真实存在 "
                  f"{pct(len(real) / len(quoted))}%，含金标准 {pct(len(sup) / len(quoted))}%")
        summary[cfg] = {"per_type": per, "stale": len(stale), "n_ku": len(ku),
                        "invent": len(inv), "n_abs": len(abst),
                        "over_abs": len(over), "quoted": len(quoted),
                        "ev_real": len(real), "ev_supports": len(sup), "n": len(rs)}

    # 配置间配对差（同一 probe 同一对话）
    cfgs = list(by_cfg)
    if len(cfgs) > 1:
        base = cfgs[0]
        key = lambda r: (r["dialogue_id"], r["probe_id"])
        bmap = {key(r): r["correct"] for r in by_cfg[base]}
        print(f"\n===== 配对差（相对 {base}）")
        for cfg in cfgs[1:]:
            diffs = [int(r["correct"]) - int(bmap[key(r)]) for r in by_cfg[cfg]
                     if key(r) in bmap]
            if not diffs:
                continue
            m, lo, hi = boot_ci([d > 0 for d in diffs])
            gain, gl, gh = boot_ci([d < 0 for d in diffs])
            print(f"  {cfg} - {base}: 净提升 {pct(m)}pp（{cfg} 对 {base} 错 {pct(gain)}pp），"
                  f"n={len(diffs)}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        print(f"\n汇总写入 {args.json_out}")


if __name__ == "__main__":
    main()
