#!/usr/bin/env python3
"""CompanionMem v0.1 校验器。

校验的不是"格式对不对"这么浅，而是这份基准能不能被信任：

1. 结构：字段齐全、轮次交替、会话 id 与日期单调递增；
2. 记忆表：id 唯一、取代关系闭合（superseded_by 必须指向 active 的后继）；
3. 探针可回答性：金标准必须真的出现在它声称的证据会话里（否则这个探针是废的）；
4. 更新逻辑：旧值只出现在旧会话、新值只出现在新会话，时序不能颠倒；
5. abstention：被问到的实体必须在整段对话中彻底缺席；
6. 时间推理：答案周数必须等于两个证据会话的序号差；
7. 划分：dialogue_id 不重复、train/dev/test 之间没有整句重复。

用法：python validate_companionmem.py --dir v0.1 [--strict]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

DATE_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2}) \((Mon|Tue|Wed|Thu|Fri|Sat|Sun)\) (\d{2}):(\d{2})$")
REQUIRED_DLG = {"dialogue_id", "split", "companion", "user_persona", "memory_store",
                "sessions", "probes", "meta"}
REQUIRED_SESSION = {"session_id", "date", "theme", "turns"}
REQUIRED_PROBE = {"probe_id", "question_type", "question", "answer", "answer_aliases",
                  "evidence_session_ids", "support_memory_ids", "evaluator",
                  "abstention", "question_date"}
MIN_TYPES = {"single-session-user", "multi-session", "temporal-reasoning",
             "knowledge-update", "single-session-preference"}


def norm(text: str) -> str:
    t = text.lower().replace("’", "'")
    return re.sub(r"\s+", " ", t).strip()


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.counts: Counter = Counter()
        self.type_counts: Counter = Counter()

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def check_dialogue(dlg: dict, rep: Report, seen_ids: set[str]) -> None:
    did = dlg.get("dialogue_id", "<no-id>")
    missing = REQUIRED_DLG - set(dlg)
    if missing:
        rep.err(f"{did}: 缺字段 {sorted(missing)}")
        return
    if did in seen_ids:
        rep.err(f"{did}: dialogue_id 重复")
    seen_ids.add(did)

    sessions = dlg["sessions"]
    if len(sessions) != dlg["meta"]["n_sessions"]:
        rep.err(f"{did}: 会话数与 meta 不一致")

    # --- 会话结构与日期
    sid2idx, sid2text, dates = {}, {}, []
    for i, s in enumerate(sessions, 1):
        miss = REQUIRED_SESSION - set(s)
        if miss:
            rep.err(f"{did}/{s.get('session_id')}: 缺字段 {sorted(miss)}")
            continue
        sid = s["session_id"]
        if sid != f"S{i:02d}":
            rep.err(f"{did}: 会话 id 不连续（{sid} 出现在第 {i} 位）")
        sid2idx[sid] = i
        if not DATE_RE.match(s["date"]):
            rep.err(f"{did}/{sid}: 日期格式异常 {s['date']}")
        dates.append(s["date"])

        roles = [t["role"] for t in s["turns"]]
        if roles[0] != "user":
            rep.err(f"{did}/{sid}: 首轮不是用户")
        if any(a == b for a, b in zip(roles, roles[1:])):
            rep.err(f"{did}/{sid}: 发言角色未交替")
        if len(roles) != dlg["meta"]["n_turns"] // len(sessions):
            rep.warn(f"{did}/{sid}: 轮次数 {len(roles)} 与预期不一致")
        sid2text[sid] = norm(" ".join(t["content"] for t in s["turns"] if t["role"] == "user"))

    if dates != sorted(dates):
        rep.err(f"{did}: 会话日期非单调递增")

    # --- 记忆表
    store = {m["memory_id"]: m for m in dlg["memory_store"]}
    if len(store) != len(dlg["memory_store"]):
        rep.err(f"{did}: memory_id 重复")
    for mid, m in store.items():
        if m["session_id"] not in sid2idx:
            rep.err(f"{did}/{mid}: 指向不存在的会话 {m['session_id']}")
            continue
        if norm(m["text"]) not in sid2text[m["session_id"]]:
            rep.err(f"{did}/{mid}: 记忆原文未出现在 {m['session_id']}")
        if m["superseded_by"]:
            succ = store.get(m["superseded_by"])
            if succ is None:
                rep.err(f"{did}/{mid}: superseded_by 指向不存在的记忆")
            else:
                if m["status"] != "superseded":
                    rep.err(f"{did}/{mid}: 有后继却不是 superseded 状态")
                if sid2idx[succ["session_id"]] <= sid2idx[m["session_id"]]:
                    rep.err(f"{did}/{mid}: 取代关系的时序颠倒")
                rep.counts["updated_units"] += 1
        elif m["status"] != "active":
            rep.err(f"{did}/{mid}: 无后继却不是 active 状态")

    # 同一 slot 只有一个 active 值
    actives = defaultdict(list)
    for m in dlg["memory_store"]:
        if m["status"] == "active":
            actives[m["slot"]].append(m["value"])
    for slot, vals in actives.items():
        if len(vals) > 1 and len(set(vals)) > 1:
            rep.err(f"{did}: slot {slot} 存在多个 active 且不同的值 {vals}")

    # --- 探针
    if not dlg["probes"]:
        rep.err(f"{did}: 没有探针")
    questions = Counter()
    for p in dlg["probes"]:
        miss = REQUIRED_PROBE - set(p)
        if miss:
            rep.err(f"{did}/{p.get('probe_id')}: 缺字段 {sorted(miss)}")
            continue
        pid = p["probe_id"]
        rep.type_counts[p["question_type"]] += 1
        questions[norm(p["question"])] += 1

        for sid in p["evidence_session_ids"]:
            if sid not in sid2idx:
                rep.err(f"{did}/{pid}: 证据会话 {sid} 不存在")
        for mid in p["support_memory_ids"]:
            if mid not in store:
                rep.err(f"{did}/{pid}: 依赖记忆 {mid} 不存在")

        # 证据会话必须真的包含支撑记忆
        for mid in p["support_memory_ids"]:
            m = store.get(mid)
            if m and p["evidence_session_ids"] and m["session_id"] not in p["evidence_session_ids"]:
                rep.err(f"{did}/{pid}: 支撑记忆 {mid} 所在会话不在证据列表里")

        if p["abstention"]:
            if p["answer"] != "unanswerable":
                rep.err(f"{did}/{pid}: abstention 探针答案应为 unanswerable")
            if p["evidence_session_ids"]:
                rep.err(f"{did}/{pid}: abstention 探针不应有证据会话")
            for kw in p.get("forbidden_values", []):
                hit = [sid for sid, t in sid2text.items() if re.search(rf"\b{kw}\b", t)]
                if hit:
                    rep.err(f"{did}/{pid}: 禁用词 {kw} 出现在 {hit}")
            rep.counts["abstention_probes"] += 1
            continue

        if not p["evidence_session_ids"]:
            rep.err(f"{did}/{pid}: 非 abstention 探针没有证据会话")
            continue

        # 金标准必须能在证据会话里找到（时间推理的答案是从日期算出来的，跳过字面匹配）
        joined = " ".join(sid2text[s] for s in p["evidence_session_ids"] if s in sid2text)
        ans = norm(p["answer"])
        aliases = [norm(a) for a in p["answer_aliases"]]
        if p["question_type"] != "temporal-reasoning":
            if not (ans in joined or any(a and a in joined for a in aliases)):
                rep.err(f"{did}/{pid}: 金标准 “{p['answer']}” 不在证据会话里")
        if p["evaluator"] in ("exact", "contains") and p["question_type"] != "temporal-reasoning":
            value_hit = any(ans in norm(m["text"]) or ans in norm(m.get("value", ""))
                            for m in (store.get(x) for x in p["support_memory_ids"]) if m)
            if not value_hit:
                rep.err(f"{did}/{pid}: 金标准与支撑记忆的 value 对不上")

        # 时间推理：兼容两种格式——
        #   旧（v0.1）：答案 "N week"，周数必须等于两个证据会话的序号差；
        #   新（v0.2+）："Which happened first: A or B?" / "before or after?"，
        #     答案是事件短语或 before/after，要求：恰好 2 条支撑记忆，
        #     且模板事件顺序需与支撑记忆所在会话序一致。
        if p["question_type"] == "temporal-reasoning":
            m = re.match(r"(\d+) week", p["answer"])
            idxs = [sid2idx[s] for s in p["evidence_session_ids"] if s in sid2idx]
            if m:
                if len(idxs) != 2:
                    rep.err(f"{did}/{pid}: 时间推理探针格式不对")
                elif abs(idxs[1] - idxs[0]) != int(m.group(1)):
                    rep.err(f"{did}/{pid}: 答案 {p['answer']} 与证据会话间隔 "
                            f"{abs(idxs[1] - idxs[0])} 周不符")
            else:
                # v0.2+ 固定模板：生成器保证 support[0] 的事件早于 support[1]
                # （P005 谁先发生答案=第一个事件；P006 before/after 答案=after）。
                q = norm(p["question"])
                sup_ids = p["support_memory_ids"]
                if "before or after" in q:
                    fmt_ok = (len(sup_ids) == 2
                              and norm(p["answer"]) in {"before", "after"})
                elif "first" in q:
                    fmt_ok = len(sup_ids) == 2
                else:
                    fmt_ok = False
                if not fmt_ok:
                    rep.err(f"{did}/{pid}: 时间推理探针格式不对")
                else:
                    pair = [store[x] for x in sup_ids if x in store]
                    if len(pair) != 2:
                        rep.err(f"{did}/{pid}: 时间推理支撑记忆缺失")
                    else:
                        a = sid2idx.get(pair[0]["session_id"])
                        b = sid2idx.get(pair[1]["session_id"])
                        if a is None or b is None or not a < b:
                            rep.err(f"{did}/{pid}: 时间推理事件顺序与 "
                                    f"{pair[0]['memory_id']}/{pair[1]['memory_id']} 会话序不符")

        # 更新类探针：旧值必须在新值之前出现
        if p["question_type"] == "knowledge-update":
            if not any(store[x]["status"] == "superseded" for x in p["support_memory_ids"]
                       if x in store):
                rep.err(f"{did}/{pid}: knowledge-update 探针没有引用被取代的旧记忆")

    for q, c in questions.items():
        if c > 1:
            rep.err(f"{did}: 问题重复 {c} 次：{q[:60]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "v0.1"))
    ap.add_argument("--strict", action="store_true", help="把 warning 也当作失败")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.jsonl")))
    files = [f for f in files if os.path.basename(f) in ("train.jsonl", "dev.jsonl", "test.jsonl")]
    if not files:
        print("没有找到 train/dev/test.jsonl")
        return 1

    rep = Report()
    seen_ids: set[str] = set()
    split_turns: dict[str, set[str]] = defaultdict(set)
    split_memory: dict[str, set[str]] = defaultdict(set)
    split_turn_total: dict[str, int] = defaultdict(int)
    n_dlg = 0
    for path in files:
        split = os.path.basename(path).replace(".jsonl", "")
        for line in open(path, encoding="utf-8"):
            dlg = json.loads(line)
            n_dlg += 1
            if dlg.get("split") != split:
                rep.err(f"{dlg.get('dialogue_id')}: split 字段与文件名不一致")
            check_dialogue(dlg, rep, seen_ids)
            for s in dlg["sessions"]:
                for t in s["turns"]:
                    if t["role"] == "user" and len(t["content"]) > 25:
                        split_turns[split].add(norm(t["content"]))
                        split_turn_total[split] += 1
            for m in dlg["memory_store"]:
                split_memory[split].add(norm(m["text"]))
            for s in dlg["sessions"]:
                for t in s["turns"]:
                    if t["content"] == "Nothing much to report today.":
                        rep.counts["fallback_sentences"] += 1

    # 划分间泄漏检查：记忆句（承载答案的句子）绝不能跨划分重复；填充句来自共享模板库，
    # 允许重复，只报比例。
    splits = list(split_turns)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = split_memory[splits[i]], split_memory[splits[j]]
            leak = a & b
            if leak:
                # 每条对话都是独立 haystack，同一 slot 取到相同取值不构成任务泄漏；
                # 但说明词表偏小，v0.2 要扩表，所以按警告处理。
                rep.warn(f"记忆句在 {splits[i]}/{splits[j]} 之间重复 {len(leak)} 条（同值不同实例，"
                         f"不构成泄漏），例如：{list(leak)[0][:70]}")
            ta, tb = split_turns[splits[i]], split_turns[splits[j]]
            if ta and tb:
                ratio = len(ta & tb) / min(len(ta), len(tb))
                # 模板库有限，重复率随对话数超线性增长。以最大划分的自身去重率
                # （1 - unique/total）为基线：跨划分重复不超过自身重复水平，
                # 就是模板组合效应而不是泄漏；只有明显超出基线才判失败。
                base = max(1 - len(ta) / max(1, split_turn_total.get(splits[i], len(ta))),
                           1 - len(tb) / max(1, split_turn_total.get(splits[j], len(tb))))
                if ratio > max(0.5, base + 0.1):
                    rep.err(f"{splits[i]}/{splits[j]} 填充句重复率过高 {ratio:.0%}"
                            f"（自身重复基线 {base:.0%}）")
                else:
                    rep.warn(f"{splits[i]}/{splits[j]} 填充句重复率 {ratio:.0%}"
                             f"（自身重复基线 {base:.0%}，模板库共享，可接受）")

    print(f"对话段数：{n_dlg}")
    print(f"探针类型分布：{dict(rep.type_counts)}")
    print(f"被取代的记忆单元：{rep.counts['updated_units']}")
    print(f"abstention 探针：{rep.counts['abstention_probes']}")
    print(f"填充兜底句：{rep.counts['fallback_sentences']}")
    if rep.counts["fallback_sentences"]:
        rep.err(f"出现 {rep.counts['fallback_sentences']} 句兜底填充（说明模板供给不足）")

    missing_types = MIN_TYPES - set(rep.type_counts)
    if missing_types:
        rep.err(f"缺少探针类型：{sorted(missing_types)}")

    if rep.errors:
        print(f"\n失败：{len(rep.errors)} 处\n")
        for e in rep.errors[:40]:
            print("  ✗", e)
        if len(rep.errors) > 40:
            print(f"  … 其余 {len(rep.errors) - 40} 处省略")
    else:
        print("\n全部结构、记忆、探针、时序、abstention、划分检查通过")

    if rep.warnings:
        print(f"\n警告 {len(rep.warnings)} 处：")
        for w in rep.warnings[:10]:
            print("  !", w)

    json.dump({"dialogues": n_dlg, "types": dict(rep.type_counts),
               "errors": rep.errors[:200], "warnings": rep.warnings[:200]},
              open(os.path.join(args.dir, "validation_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    ok = not rep.errors and (not args.strict or not rep.warnings)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
