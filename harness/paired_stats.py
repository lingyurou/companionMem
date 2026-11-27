#!/usr/bin/env python3
"""关键配对差的 bootstrap 显著性：c5−c2（检索缺口）与 c7−c5（全文 vs 精准记忆）。

用法：python3 paired_stats.py ../runs/v03_dev_qwen25_32b_awq.jsonl [more.jsonl ...]
"""
import collections
import json
import random
import sys


def boot_ci(diff: list[int], n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    m = sum(diff) / len(diff)
    vals = []
    for _ in range(n):
        s = [diff[rng.randrange(len(diff))] for _ in range(len(diff))]
        vals.append(sum(s) / len(s))
    vals.sort()
    return m, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def main() -> None:
    rows = []
    for p in sys.argv[1:]:
        rows += [json.loads(l) for l in open(p) if l.strip()]
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["dialogue_id"], r["probe_id"])][r["config"]] = r["correct"]
    pairs = [("c5", "c2", "检索缺口 c5−c2"), ("c7", "c5", "全文−神谕 c7−c5"),
             ("c2", "c0", "BM25−无记忆 c2−c0")]
    print(f"n(probe)={len(by)}")
    for a, b, label in pairs:
        diff = [v[a] - v[b] for v in by.values() if a in v and b in v]
        if not diff:
            continue
        m, lo, hi = boot_ci(diff)
        sig = "" if lo <= 0 <= hi else "  *显著*"
        print(f"  {label}: {100 * m:+.1f}pp  95%CI [{100 * lo:+.1f}, {100 * hi:+.1f}]"
              f"  n={len(diff)}{sig}")


if __name__ == "__main__":
    main()
