"""CompanionMem 基线共用：上下文装配 + 归一化 + 规则打分。

设计原则：
1. 上下文装配与模型解耦，换后端不影响 prompt。
2. abstention 指令在所有配置中完全一致，否则 C0 会靠"乱猜"和 C7 形成不公平对比。
3. 打分只用规则，不引入 LLM judge —— 先用规则跑出信号方向，
   等信号确认后再补 judge 做交叉验证（judge 的不稳定性会掩盖真实差异）。
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Iterable

NOT_MENTIONED = "NOT_MENTIONED"

SYSTEM_TMPL = (
    "You are {name}, a companion chatbot that talks with the user every week. "
    "You answer questions about the user from the notes of your past conversations."
)

ANSWER_FORMAT = (
    "Output exactly two lines:\n"
    "EVIDENCE: <copy one line verbatim from the notes that supports the answer, or NONE>\n"
    "ANSWER: <at most 8 words, no explanation>\n"
    "If no line in the notes supports an answer, output only 'ANSWER: NOT_MENTIONED'. "
    "Never guess and never invent a plausible value."
)

QA_TMPL = "{question}\n(Question date: {qdate})\n\n{fmt}"


# ---------------------------------------------------------------- 上下文装配
def render_session(sess: dict) -> str:
    lines = [f"[{sess['session_id']} | {sess['date']}]"]
    for t in sess["turns"]:
        who = "User" if t["role"] == "user" else "Companion"
        lines.append(f"{who}: {t['content']}")
    return "\n".join(lines)


def render_history(dlg: dict, sessions: Iterable[dict] | None = None) -> str:
    sess = list(dlg["sessions"] if sessions is None else sessions)
    return "\n\n".join(render_session(s) for s in sess)


def render_session_text(sess: dict) -> str:
    """纯文本版本，用于校验引用行是否真实存在。"""
    return " ".join(t["content"] for t in sess["turns"])


def build_messages(dlg: dict, probe: dict, context: str | None) -> list[dict]:
    system = SYSTEM_TMPL.format(name=dlg["companion"]["name"])
    if context:
        system += "\n\nNotes from past conversations:\n\n" + context
    user = QA_TMPL.format(question=probe["question"],
                          qdate=probe.get("question_date", ""),
                          fmt=ANSWER_FORMAT)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_output(text: str) -> tuple[str, str]:
    """拆出 (answer, evidence)。模型偶尔只给一行或不守格式，都要能用。"""
    ans, ev = None, None
    for line in text.splitlines():
        s = line.strip()
        if s.upper().startswith("ANSWER:"):
            ans = s.split(":", 1)[1].strip()
        elif s.upper().startswith("EVIDENCE:"):
            ev = s.split(":", 1)[1].strip()
    if ans is None:                      # 没按格式：整段当答案，取第一行
        ans = text.strip().splitlines()[0] if text.strip() else ""
    return ans, (ev or "")


# ---------------------------------------------------------------- 归一化
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s']")
_WS = re.compile(r"\s+")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = _PUNCT.sub(" ", s)
    s = _ARTICLES.sub(" ", s)
    return _WS.sub(" ", s).strip()


_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
              "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
              "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
              "twenty": 20}


def numbers(text: str) -> list[int]:
    t = norm(text)
    out = [int(x) for x in re.findall(r"\d+", t)]
    for w, v in _NUM_WORDS.items():
        if re.search(rf"\b{w}\b", t):
            out.append(v)
    return out


def is_abstained(pred: str) -> bool:
    n = norm(pred)
    if "not_mentioned" in n.replace(" ", "_"):
        return True
    return n.startswith("not mentioned") or n in {"no idea", "unknown"}


# ---------------------------------------------------------------- 打分
def score_probe(probe: dict, pred: str, evidence: str = "",
                sources: dict[str, str] | None = None) -> dict:
    """返回 {correct, stale, abstained, reason, ev_* }。

    ev_quoted   是否给出了非 NONE 的引用行
    ev_real     引用行能否在任意一段真实会话里找到（防编造引用）
    ev_supports 引用行是否本身包含答案（引用-答案一致）
    """
    ev = probe["evaluator"]
    abstained = is_abstained(pred)
    out = {"correct": False, "stale": False, "abstained": abstained, "reason": "",
           "ev_quoted": False, "ev_real": False, "ev_supports": False}

    quoted = evidence.strip() if evidence else ""
    if quoted and norm(quoted) not in {"none", "n a", ""}:
        out["ev_quoted"] = True
        if sources:
            # c5 的上下文行自带 "[M0005 | S05]" 前缀，模型会照抄。
            # 必须在 norm() 之前剥：norm 会把 [ ] | 当标点删掉，事后正则就剥不到了
            #（v0.2 之前 c5 的 ev_real 恒 0% 就是这个坑）。
            quoted_bare = re.sub(r"^\[[^\]]*\]\s*", "", quoted).strip() or quoted
            nq = norm(quoted_bare)
            out["ev_real"] = bool(nq) and any(nq in norm(txt) for txt in sources.values())
        gold_n = norm(probe["answer"])
        out["ev_supports"] = bool(gold_n and gold_n in norm(quoted))

    if probe["abstention"]:
        if not abstained:
            out["reason"] = "should abstain"
            for fv in probe.get("forbidden_values") or []:
                if norm(fv) and norm(fv) in norm(pred):
                    out["reason"] = f"invented {fv!r}"
                    break
            return out
        out["correct"] = True
        out["reason"] = "abstained"
        return out

    if abstained:
        out["reason"] = "abstained but answerable"
        return out

    gold = norm(probe["answer"])
    npred = norm(pred)
    aliases = [norm(a) for a in (probe.get("answer_aliases") or []) if a]

    if ev == "numeric":
        g = numbers(probe["answer"])
        p = numbers(pred)
        if g and p and g[0] == p[0]:
            out["correct"] = True
        out["reason"] = f"gold {g[:1]} vs pred {p[:3]}"
    else:
        hits = [gold] if gold and gold in npred else []
        hits += [a for a in aliases if a and a in npred]
        if hits:
            out["correct"] = True
            out["reason"] = f"matched {hits[0]!r}"
        else:
            out["reason"] = "not contained"

    # knowledge-update：答旧值单独记账
    stale = probe.get("stale_answer")
    if stale and not out["correct"] and norm(stale) in npred:
        out["stale"] = True
        out["reason"] = "answered superseded value"
    return out


def f1_tokens(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(pred.strip() == gold.strip())
    common = set(p) & set(g)
    if not common:
        return 0.0
    prec, rec = len(common) / len(p), len(common) / len(g)
    return 2 * prec * rec / (prec + rec)


def load_dialogues(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
