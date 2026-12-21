#!/usr/bin/env python3
"""配对分析: c3 (BGE-M3 dense) vs c2 (BM25) 的答案准确率, 同模型 deepseek-v4-flash。

用现有 v03_{dev,test}_deepseek_v4_flash.jsonl 的 c2 记录做配对基线。
"""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "runs"


def load(path, config):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("config") == config:
            out[(r["dialogue_id"], r["probe_id"])] = r
    return out


def main():
    c2 = {}
    for sp in ("dev", "test"):
        c2.update(load(R / f"v03_{sp}_deepseek_v4_flash.jsonl", "c2"))
    c3 = load(R / "v03_c3_deepseek_v4_flash.jsonl", "c3")

    keys = sorted(set(c2) & set(c3))
    print(f"c2 records={len(c2)}  c3 records={len(c3)}  paired={len(keys)}")

    # answerable only (abstention=False)
    ans = [k for k in keys if not c2[k].get("abstention") and not c3[k].get("abstention")]
    print(f"answerable paired n={len(ans)}")

    def acc(rows, key):
        return sum(1 for k in ans if rows[k][key]) / len(ans)

    a2 = acc(c2, "correct")
    a3 = acc(c3, "correct")
    print(f"\n=== Answerable accuracy (n={len(ans)}) ===")
    print(f"c2 (BM25)   : {a2:.1%}")
    print(f"c3 (BGE-M3) : {a3:.1%}")
    print(f"delta       : {100*(a3-a2):+.1f} pp")

    # McNemar
    b = sum(1 for k in ans if not c2[k]["correct"] and c3[k]["correct"])
    c = sum(1 for k in ans if c2[k]["correct"] and not c3[k]["correct"])
    chi = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) else 0
    p = math.erfc(math.sqrt(chi / 2))
    print(f"McNemar: c3-only-correct={b}, c2-only-correct={c}, chi2={chi:.2f}, p={p:.4g}")

    # bootstrap paired diff
    random.seed(20261208)
    diffs = []
    d = [(c2[k]["correct"], c3[k]["correct"]) for k in ans]
    for _ in range(5000):
        s = [random.choice(d) for _ in range(len(d))]
        diffs.append(100 * (sum(y for _, y in s) - sum(x for x, _ in s)) / len(s))
    diffs.sort()
    print(f"bootstrap 95% CI: [{diffs[125]:.1f}, {diffs[4874]:.1f}] pp")

    # by probe type
    print("\n=== By probe type (answerable) ===")
    by = {}
    for k in ans:
        t = c2[k]["question_type"]
        by.setdefault(t, []).append(k)
    for t, ks in sorted(by.items()):
        a2t = sum(c2[k]["correct"] for k in ks) / len(ks)
        a3t = sum(c3[k]["correct"] for k in ks) / len(ks)
        print(f"{t:30s} n={len(ks):3d}  c2={a2t:5.1%}  c3={a3t:5.1%}  delta={100*(a3t-a2t):+5.1f}pp")

    # retrieval hit -> answer accuracy conditional (both hits recorded in c3 file)
    print("\n=== Conditional on retrieval hit ===")
    for name, hitkey in (("c2 (BM25)", "bm25_hit"), ("c3 (dense)", "dense_hit")):
        for hit in (True, False):
            ks = [k for k in ans if c3[k].get(hitkey) == hit]
            if not ks:
                continue
            acc_hit = sum(c3[k]["correct"] for k in ks) / len(ks)
            print(f"{name:12s} hit={str(hit):5s}  n={len(ks):3d}  acc={acc_hit:.1%}")

    # evidence faithfulness
    print("\n=== Evidence faithfulness (answerable) ===")
    for name, rows in (("c2", c2), ("c3", c3)):
        q = sum(1 for k in ans if rows[k].get("ev_quoted"))
        real = sum(1 for k in ans if rows[k].get("ev_real"))
        sup = sum(1 for k in ans if rows[k].get("ev_supports"))
        print(f"{name}: quoted={q/len(ans):.1%}  real={real/len(ans):.1%}  supports={sup/len(ans):.1%}")


if __name__ == "__main__":
    main()
