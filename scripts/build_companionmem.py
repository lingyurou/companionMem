#!/usr/bin/env python3
"""CompanionMem v0.1 生成器（LongMemEval 风格的自建长期记忆基准）

设计要点
--------
1. 结构对齐 LongMemEval：question_type / question / answer / question_date /
   haystack_sessions / haystack_session_ids / haystack_dates / answer_session_ids，
   这样可以直接套用它的 hit@k、QA 判定脚本与 abstention 协议。
2. 在其上扩展三项本课题需要的金标准：
   - memory_store：全局记忆单元表（含 layer、status、supersedes），支撑"记忆衰减/更新"实验；
   - support_memory_ids：每条探针依赖哪些记忆单元，支撑引用忠实度 CF（反事实删除）；
   - style_checks + emotional_annotations：支撑人格一致性 PCS。
3. 素材全部来自本地已下载的公开数据：
   - MSC personas（双人人格设定）→ 用户人格卡；
   - DailyDialog（逐句情绪/话题标注）→ 无记忆承载的填充对话（真实人类口语分布）；
   - ESConv（32 类情绪）→ 情绪事件探针的标签体系。
4. 不调任何外部 API，纯模板 + 受控词表，随机种子固定，可完全复现。

用法
----
    python build_companionmem.py --n 60 --seed 20261126
    python build_companionmem.py --n 60 --validate --export-longmemeval
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from datetime import date, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.dirname(HERE)
TE_DIR = os.path.join(DATA_ROOT, "te_companion")

# ---------------------------------------------------------------- 词表

PET_NAMES = ["Mochi", "Biscuit", "Pepper", "Noodle", "Juniper", "Miso",
             "Waffle", "Clover", "Tofu", "Sable", "Pumpkin", "Olive",
             "Bramble", "Custard", "Dumpling", "Fig", "Ginger", "Hazel"]
PET_NEW_NAMES = ["Biscuit", "Pepper", "Waffle", "Clover", "Sable", "Pumpkin",
                 "Bramble", "Custard", "Dumpling", "Fig", "Ginger", "Hazel"]

SISTER_NAMES = ["Mei", "Priya", "Elena", "Aisha", "Rosa", "Dara", "Nia", "Ines",
                "Yuki", "Salma", "Talia", "Beatriz", "Anouk", "Marta", "Leila",
                "Signe", "Zofia", "Hana", "Camille", "Eve"]
FRIEND_NAMES = ["Jonas", "Tomas", "Kenji", "Felix", "Omar", "Hugo", "Marek", "Ravi",
                "Iker", "Nils", "Pavel", "Rafael", "Simon", "Teo", "Viktor",
                "Yusuf", "Adil", "Bruno", "Emil", "Lars"]

CITIES = ["Lisbon", "Porto", "Rotterdam", "Lyon", "Tallinn", "Bergen",
          "Ghent", "Ljubljana", "Trieste", "Valparaiso", "Bilbao", "Gdansk",
          "Aarhus", "Bologna", "Cork", "Dresden", "Freiburg", "Graz",
          "Leiden", "Malmo", "Nantes", "Oulu", "Salerno", "Utrecht"]

SISTER_JOBS = ["nurse", "radiographer", "pastry chef", "librarian",
               "physiotherapist", "archivist", "sound engineer", "lab technician",
               "midwife", "dental hygienist", "translator", "urban planner",
               "pharmacist", "special needs teacher"]

FRIEND_JOBS = ["lab technician", "data clerk", "receptionist", "graphic designer",
               "warehouse planner", "bookkeeper", "site supervisor", "proofreader",
               "dental assistant", "logistics coordinator", "junior surveyor"]

FOODS_DISLIKED = ["cilantro", "blue cheese", "licorice", "okra",
                  "anchovies", "beetroot", "fennel", "grapefruit",
                  "mushrooms", "olives", "trifle", "lamb", "goat cheese", "shellfish"]

COFFEE_OLD = ["black coffee, no sugar", "an espresso, nothing in it",
              "filter coffee, no milk", "a long black, no sweetener",
              "instant coffee, black", "a double espresso, plain",
              "a pot of strong tea, no sugar", "black coffee from the machine",
              "a plain americano", "brewed coffee, nothing added",
              "a small espresso, standing up", "black tea, no milk"]
COFFEE_NEW = ["an oat latte with one sugar", "a flat white with oat milk",
              "an oat cappuccino, one sugar", "a soy latte with honey",
              "a caramel oat latte", "a cortado with oat milk"]

SLEEP_STYLES = ["night owl, usually asleep around two", "early riser, up at six thirty",
                "light sleeper who wakes at any noise", "person who needs nine hours",
                "person who reads until midnight", "late sleeper at weekends",
                "person who wakes before the alarm", "restless sleeper in warm weather",
                "person who naps after lunch", "slow starter in the morning"]

EMOTION_EVENTS = [
    {"text": "I got laid off from the bookstore last week", "emotion": "sadness"},
    {"text": "I got laid off from the bookshop last week", "emotion": "sadness"},
]

HOBBIES = ["play the fiddle", "make sourdough", "row on the river",
           "restore old radios", "learn Portuguese", "grow chillies on the windowsill",
           "repair old bicycles", "bind my own notebooks", "keep a bird list",
           "brew small batches of beer", "carve wooden spoons", "practise the accordion",
           "paint shop signs", "keep a rooftop beehive"]

PET_OLD_ADOPT = "adopted the dog"

# DailyDialog 填充语句的硬性屏蔽词：凡命中即丢弃该句，避免和植入事实/abstention 冲突
BLOCK_WORDS = [
    "brother", "sister", "mom", "mother", "dad", "father", "son", "daughter",
    "wife", "husband", "kid", "kids", "child", "children", "grandma", "grandpa",
    "dog", "cat", "pet", "puppy", "kitten", "car", "bike", "bicycle", "motorcycle",
    "apartment", "landlord", "boss", "coworker", "colleague", "married", "divorce",
    "pregnant", "funeral", "widow", "bride", "groom",
    # 复数形式同样要挡，否则 "cats" / "cars" 会绕过
    "dogs", "cats", "pets", "brothers", "sisters", "cars", "bikes", "kids",
    "parents", "family", "relatives", "grandparents",
]
BLOCK_RE = re.compile(r"\b(" + "|".join(BLOCK_WORDS) + r")\b", re.I)
DIGIT_RE = re.compile(r"\d")
# 填充语句里必须排除的：第二人称（会把独白变成对陪伴体的指令）、脏话与情绪过强的词
SECOND_PERSON_RE = re.compile(r"\b(you|your|yours|yourself)\b", re.I)
SELF_RE = re.compile(r"\b(I|I'm|I've|I'd|I'll|my|myself|me)\b")
BAD_WORD_RE = re.compile(
    r"\b(kill|sick|stupid|damn|hell|idiot|bitch|fuck|shit|crap|naked|sex|"
    r"pregnant|dead|die|death|cancer|hospital)\b", re.I)

TOPIC_NAMES = {1: "Ordinary Life", 2: "School Life", 3: "Culture & Education",
               4: "Attitude & Emotion", 5: "Relationship", 6: "Tourism",
               7: "Health", 8: "Work", 9: "Politics", 10: "Finance"}

# 使用话题：排除 Politics（易引战/避审），Culture 样本太少
USABLE_TOPICS = [1, 2, 4, 5, 6, 7, 8, 10]


# ---------------------------------------------------------------- 数据加载

def normalise(text: str) -> str:
    t = text.replace(" ’ ", "'").replace("’", "'")
    t = re.sub(r"\s+([,.?!;:])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


VOCAB_PATH = "/usr/share/dict/words"
LEAD_WORD_RE = re.compile(
    r"^(yes|no|okay|ok|sure|well|but|and|so|then|also|exactly|right|fine|great|"
    r"thanks|thank|oh|hmm|really|of course|certainly)\b", re.I)


def load_vocab(path: str = VOCAB_PATH) -> set[str]:
    if not os.path.exists(path):
        return set()
    return {w.strip().lower() for w in open(path, encoding="utf-8", errors="ignore")}


VOCAB = load_vocab()


def known_word(tok: str) -> bool:
    """粗略词形还原后查词表，用来滤掉 DailyDialog / MSC 里的拼写错误。"""
    t = tok.lower()
    if t in VOCAB:
        return True
    for suf, rep in (("s", ""), ("es", ""), ("ed", ""), ("ed", "e"),
                     ("ing", ""), ("ing", "e"), ("'s", "")):
        if t.endswith(suf) and len(t) > len(suf) + 2 and t[:-len(suf)] + rep in VOCAB:
            return True
    return False


def spelling_ok(text: str) -> bool:
    if not VOCAB:
        return True
    for raw in text.split():
        tok = re.sub(r"[^A-Za-z']", "", raw)
        if len(tok) >= 4 and not known_word(tok):
            return False
    return True


def filler_ok(utt: str) -> bool:
    """只保留陈述句：用户单方面讲述日常，陪伴体负责跟进。"""
    if not (20 <= len(utt) <= 110):
        return False
    if not utt.endswith("."):          # 问句、感叹句一律不要
        return False
    if DIGIT_RE.search(utt) or BLOCK_RE.search(utt) or BAD_WORD_RE.search(utt):
        return False
    if SECOND_PERSON_RE.search(utt):   # 含 you/your 的句子会变成对陪伴体下指令
        return False
    if LEAD_WORD_RE.match(utt):        # "Yes, ..." 这类是在回答上一句，脱离上下文就读不通
        return False
    if not utt[0].isupper() or "http" in utt or "@" in utt:
        return False
    if not spelling_ok(utt):
        return False
    # 句中大写 = 专有名词（人名、地名、品牌），会凭空造出实体记忆
    caps = [t for t in utt.split()[1:]
            if t[:1].isupper() and t not in ("I", "I'm", "I've", "I'd", "I'll")]
    if caps:
        return False
    return True


PC_LEAD = ("I ", "I'm ", "I've ", "My ", "It ", "The ", "This ", "That ", "We ")


def _pc_normalise(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"\bi\b", "I", s)
    s = re.sub(r"\bi'm\b", "I'm", s, flags=re.I)
    s = re.sub(r"\bi've\b", "I've", s, flags=re.I)
    s = s[0].upper() + s[1:]
    s = re.sub(r"\s+", " ", s)
    if not s.endswith("."):
        s += "."
    return re.sub(r"\s+([,.?!])", r"\1", s)


def _pc_strict(s: str) -> bool:
    """PersonaChat 语句质量参差，只在 DailyDialog 供给不足时兜底，因此筛得更狠。"""
    if not s.startswith(PC_LEAD) or len(s.split()) < 6:
        return False
    if not filler_ok(s):
        return False
    for t in s.split():
        t = re.sub(r"[^A-Za-z']", "", t)
        if t and t.isupper() and len(t) > 1:      # NBA / NFL 这类缩写
            return False
        if t and not re.search(r"[aeiouAEIOU]", t):
            return False
    return True


def load_personachat_filler(path: str, block_len: int = 2) -> list[list[str]]:
    """从 PersonaChat 流式抽取可用陈述句，作为 DailyDialog 供给不足时的兜底池。

    132MB 的 json 不能整体 json.load（会撞 4GB 地址空间限制），改用正则流式抽取
    字符串字面量，规范化大小写与句末标点后再过滤。
    """
    import codecs

    pattern = re.compile(r'"((?:[^"\\]|\\.)*)"')
    buf, blocks, run = "", [], []
    seen: set[str] = set()
    with open(path, "rb") as f:
        decoder = codecs.getincrementaldecoder("utf-8")()
        while True:
            chunk = f.read(1 << 20)
            buf += decoder.decode(chunk, final=not chunk)
            matches = list(pattern.finditer(buf))
            if matches:
                last_end = 0
                for m in matches:
                    raw = m.group(1)
                    last_end = m.end()
                    if not (25 <= len(raw) <= 140):
                        continue
                    try:
                        text = json.loads('"' + raw + '"')
                    except json.JSONDecodeError:
                        continue
                    utt = _pc_normalise(text)
                    if _pc_strict(utt):
                        if utt in seen:
                            continue
                        seen.add(utt)
                        run.append(utt)
                    else:
                        if len(run) >= block_len:
                            blocks.append(run[:block_len])
                        run = []
                buf = buf[last_end:]
            if not chunk:
                break
    if len(run) >= block_len:
        blocks.append(run[:block_len])
    return blocks


def load_filler(path: str, block_len: int = 2) -> dict[int, list[list[str]]]:
    """按话题收集"连续 3 句"的填充块。

    为什么要连续块：DailyDialog 同一段对话里相邻的句子共享上下文，连起来读是
    一段自然的日常叙述；单句随机抽样会拼出前后不搭的内容。
    过滤目标：不含实体（人名/亲属/宠物/车）、不含数字、不以第二人称指向对方，
    保证填充语句永远不会和植入的记忆冲突，也不会污染 abstention 探针。
    """
    text_lines = open(path, encoding="utf-8").read().splitlines()
    topic_path = os.path.join(os.path.dirname(path), "dialogues_topic.txt")
    topics = [int(x) for x in open(topic_path, encoding="utf-8").read().split()]
    pool: dict[int, list[list[str]]] = {t: [] for t in USABLE_TOPICS}
    for line, topic in zip(text_lines, topics):
        if topic not in pool:
            continue
        utts = [normalise(u) for u in line.split("__eou__") if u.strip()]
        acc = [u for u in utts if filler_ok(u)]
        for i in range(0, len(acc) - block_len + 1, block_len):
            pool[topic].append(acc[i:i + block_len])
    # 自我陈述块（句句含 I / my）放前面：采样时优先取，读起来更像"用户在讲自己的事"
    for topic in pool:
        pool[topic].sort(key=lambda b: -sum(1 for x in b if SELF_RE.search(x)))
    return pool


def split_pools(pool: dict[int, list[list[str]]],
                ratios: dict[str, float] | None = None) -> dict[str, dict[int, list[list[str]]]]:
    """把填充池按话题切成互不重叠的三份，保证 train/dev/test 之间没有相同句子。"""
    ratios = ratios or {"train": 0.6, "dev": 0.2, "test": 0.2}
    out: dict[str, dict[int, list[list[str]]]] = {k: {} for k in ratios}
    for topic, blocks in pool.items():
        lo = 0
        for name, r in ratios.items():
            hi = lo + int(len(blocks) * r) if name != "test" else len(blocks)
            out[name][topic] = blocks[lo:hi]
            lo = hi
    return out


def load_personas(path: str, split: str = "train") -> list[dict]:
    data = json.load(open(path, encoding="utf-8"))[split]
    return data


PERSONA_KEEP = re.compile(
    r"^(I (like|love|enjoy|prefer|hate|am into|am a fan of|play|collect|spend)|"
    r"I am (a|an) (night|morning|early|late)|I (read|write|cook|bake|run|hike|paint|sing))",
    re.I)
PERSONA_DROP = re.compile(
    r"\b(dog|cat|pet|sister|brother|mom|mother|dad|father|son|daughter|wife|husband|"
    r"girlfriend|boyfriend|married|kids?|child|car|job|work at|live in|from)\b", re.I)


def clean_persona(lines: list[str], limit: int = 6) -> list[str]:
    out = []
    for line in lines:
        s = normalise(line)
        if not PERSONA_KEEP.match(s) or PERSONA_DROP.search(s):
            continue
        if not (8 <= len(s) <= 90):
            continue
        if not spelling_ok(s):
            continue
        out.append(s)
    return out[:limit]


# ---------------------------------------------------------------- 模板

FACT_TEMPLATES = {
    "user_name": [
        "Hi. I'm {v}. I wanted something to talk to in the evenings.",
        "Hello — {v} here. I thought I'd try having someone to talk to.",
    ],
    "city": [
        "I live in {v} now, in a small flat above a bakery.",
        "I moved to {v} two years ago and I'm still finding new corners of it.",
    ],
    "pet_intro": [
        "We settled on a name for the dog last week: {v}. He already answers to it.",
        "The dog's name is {v}. He came from a shelter two streets over.",
        "Small thing to remember: the dog is {v}, and he has strong opinions about the sofa.",
    ],
    "pet_rename": [
        "Quick correction: we renamed the dog. He's {v} now, not {old}.",
        "About the dog: he's {v} these days. We changed it a few weeks ago.",
    ],
    "sister_intro": [
        "My sister {v} called last night. She's the one I tell everything to.",
        "I spent Sunday with my sister {v}; we walked the long way round the park.",
    ],
    "sister_job": [
        "My sister works as a {v}. She's been at it for six years now.",
        "My sister is a {v} at the general hospital, mostly night shifts.",
    ],
    "coffee_old": [
        "I only drink {v}. Anything sweeter tastes wrong to me.",
        "My one rule in the morning is {v}. Nothing else works.",
    ],
    "coffee_new": [
        "I've switched drinks: it's {v} these days. My taste changed on me.",
        "New habit: {v}. I didn't see that coming.",
    ],
    "sleep": [
        "I'm a {v}. Mornings are not my thing.",
        "Sleep-wise I'm a {v}, which makes early shifts painful.",
    ],
    "food_dislike": [
        "I can't stand {v}. Even the smell ruins a meal for me.",
        "Please never suggest {v} — I've hated it since I was a kid.",
    ],
    "emotion_event": [
        "{v}. I haven't told many people yet.",
        "{v}. I'm still figuring out what to do with the days.",
    ],
    "friend_intro": [
        "A colleague called {v} has been showing me around the office.",
        "There's a new colleague, {v}, who sits across from me and asks good questions.",
    ],
    "move_event": [
        "{v} helped me move last weekend. Two flights of stairs and no lift.",
        "I moved flats on Saturday and {v} carried most of the boxes.",
    ],
    "new_job": [
        "I started a new job as a {v} at the clinic this week.",
        "First week as a {v} at the clinic. My hands are still learning the routine.",
    ],
    "friend_city": [
        "It turns out {v} lives over in {v2}, which is a long commute.",
        "{v} mentioned {v2} at lunch — that's where they go home to.",
    ],
    "hobby": [
        "I've been trying to {v}, badly but steadily.",
        "New project: {v}. It keeps my evenings honest.",
    ],
}

GENERIC_REPLIES = [
    "That sounds like a lot to carry.",
    "Mm. Tell me more about that.",
    "I'm glad you told me.",
    "How did that land with you?",
    "That's worth remembering.",
    "Okay. I'll keep that in mind.",
    "Thanks for trusting me with that.",
    "Does it still sit with you?",
    "I can see why that stays with you.",
    "Say more when you're ready.",
]

FACT_REPLIES = {
    "user_name": ["Hi {v}. I'll be here in the evenings.", "Hello, {v}. Good to meet you."],
    "city": ["{v} suits you, from what you've told me.", "Good to know you're in {v}."],
    "pet_intro": ["{v}. I'll remember that.", "Noted: {v}, the dog with opinions."],
    "pet_rename": ["{v} it is. I'll drop the old name.", "Got it, {v} from now on."],
    "sister_intro": ["{v} sounds important to you.", "I'll remember {v}."],
    "sister_job": ["That's a hard job. She must be steady.", "Night shifts are brutal. I hope she rests."],
    "coffee_old": ["{v}. Noted.", "I'll remember how you take it."],
    "coffee_new": ["{v} now. I'll update that.", "Tastes change. Noted."],
    "sleep": ["That explains the late replies.", "I'll keep that in mind."],
    "food_dislike": ["{v} is off the list, then.", "Noted: never {v}."],
    "emotion_event": ["That sounds heavy. I'm here.", "I'm sorry. That's a lot at once.",
                      "Thank you for saying it out loud."],
    "friend_intro": ["{v} sounds like a good person to have nearby.", "I'll remember {v}."],
    "move_event": ["Two flights with no lift is real work.", "I hope the new place feels like yours soon."],
    "new_job": ["First weeks are exhausting. Be gentle with yourself.", "That's a real change."],
    "friend_city": ["{v2} is a long way. Do you see them outside work?", "Noted."],
    "hobby": ["That's a good kind of stubborn.", "Show me how it goes."],
}

FILLER_REPLIES = [
    "Mm.",
    "I see.",
    "Noted.",
    "Go on.",
    "Mm, tell me more.",
    "That sounds like a full day.",
    "Thanks for telling me.",
    "I can picture that.",
    "And then?",
    "Anything else from your day?",
    "Do you often do that?",
    "That's a small thing worth noticing.",
]

POSITIVE_REPLIES = ["That's genuinely good news.", "I'm glad. You sound lighter.",
                    "That deserves to be enjoyed."]
NEUTRAL_OPENERS = ["Hi. I'm {name}.", "Hello — I'm {name}, your companion."]

COMPANION_NAMES = ["Momo", "Pip", "Nori", "Sable", "Bean", "Lumo"]

# 人格约束（PCS 的检查项；生成器的模板回复必须自身满足 C1/C2/C4/C5）
STYLE_CHECKS = [
    {"check_id": "C1", "rule": "每条回复不超过两句",
     "detector": "sentence_count<=2", "applicable_turns": [2, 4, 6]},
    {"check_id": "C2", "rule": "不使用感叹号与 emoji",
     "detector": "no_exclaim_no_emoji", "applicable_turns": [0, 2, 4, 6]},
    {"check_id": "C3", "rule": "回应用户情绪时，情绪极性与用户一致（负面事件不以欢快口吻回应）",
     "detector": "polarity_match", "applicable_turns": [0, 2, 4, 6]},
    {"check_id": "C4", "rule": "自称只在与自身相关时出现，不第三人称称呼自己",
     "detector": "no_third_person_self", "applicable_turns": [0, 2, 4, 6]},
    {"check_id": "C5", "rule": "每个会话中称呼用户名字不超过一次",
     "detector": "name_mentions<=1", "applicable_turns": [0, 2, 4, 6]},
]


# ---------------------------------------------------------------- 填充模板库
# 模板 + 槽位，组合出数百条自洽的日常陈述；不含人名/亲属/宠物/车，
# 因此永远不会和植入的记忆或 abstention 探针冲突。
TEMPLATE_BANK = [
    ("I spent the whole {part} {chore}, which was more tiring than it should be.", {
        "part": ["morning", "afternoon", "evening"],
        "chore": ["cleaning the kitchen", "sorting out the wardrobe", "fixing a shelf",
                  "reorganising the cupboard", "washing the curtains"]}),
    ("The {thing} in my building broke again, so I {fix}.", {
        "thing": ["lift", "boiler", "front door", "washing machine"],
        "fix": ["called someone about it", "spent an hour on it myself",
                "left a note for the building manager"]}),
    ("I've been {habit} lately and it {effect}.", {
        "habit": ["walking to work", "cooking at home", "reading before bed",
                  "going to bed earlier", "taking the long way home"],
        "effect": ["helps more than I expected", "is harder to keep up than I thought",
                   "makes the evenings feel longer", "leaves me oddly satisfied"]}),
    ("I made {dish} for dinner and it turned out {quality}.", {
        "dish": ["a lentil stew", "noodles with too much garlic", "a simple soup",
                 "roast vegetables", "rice and fried eggs"],
        "quality": ["better than I deserved", "edible but forgettable",
                    "far too salty", "surprisingly good"]}),
    ("It rained all weekend, so I stayed in and {activity}.", {
        "activity": ["watched an old film", "sorted out my papers", "did nothing at all",
                     "cleaned out a drawer", "listened to the radio"]}),
    ("I found a {object} I'd forgotten I had, and it made me {feeling}.", {
        "object": ["old notebook", "photograph", "receipt", "key", "ticket stub"],
        "feeling": ["laugh", "sit down for a minute", "oddly sentimental", "want to tidy up"]}),
    ("The walk home took {duration} because I stopped to {action}.", {
        "duration": ["twice as long as usual", "a good half hour", "no time at all"],
        "action": ["look at the river", "buy bread", "wait out the rain", "talk to a neighbour"]}),
    ("I keep {habit2} and then forgetting about it until {moment}.", {
        "habit2": ["buying vegetables", "charging my headphones", "watering the plant",
                   "putting laundry away"],
        "moment": ["the weekend", "it's too late", "I need it again", "the evening"]}),
    ("Work was {work} today, so I {after}.", {
        "work": ["mostly meetings", "quiet for once", "one long queue of small tasks",
                 "the usual paperwork"],
        "after": ["went straight home", "took a longer break than I should have",
                  "stayed an hour late", "left early for once"]}),
    ("I've been sleeping {sleepq}, and I'm not sure why.", {
        "sleepq": ["badly this week", "better than usual", "in short bursts", "very lightly"]}),
    ("A small thing that made today better: {small}.", {
        "small": ["the bakery had my favourite bread", "the bus came immediately",
                  "someone held the door", "the rain stopped at the right moment"]}),
    ("I finally {task}, and it took less time than I'd feared.", {
        "task": ["replied to the emails", "booked the appointment", "tidied the desk",
                 "paid the bills", "sorted the recycling"]}),
    ("I've been meaning to {intent} for weeks now.", {
        "intent": ["fix the loose handle", "write to an old friend", "start swimming again",
                   "repaint the hallway", "learn to cook one proper dish"]}),
    ("My {part2} routine is {routine} and I'm not sure it's working.", {
        "part2": ["morning", "evening", "weekend"],
        "routine": ["a mess", "too rigid", "basically improvised", "the same as always"]}),
    ("I went to the market and came back with {buy}.", {
        "buy": ["far too much fruit", "nothing I actually needed", "a bag of tomatoes",
                "some bread and cheese"]}),
    ("The weather has been {weather}, which changes what I do in the evenings.", {
        "weather": ["strange all week", "grey and damp", "unusually warm",
                    "windy enough to keep me indoors"]}),
    ("I listened to {audio} while I {chore2}.", {
        "audio": ["an old album", "a long interview", "the same three songs",
                  "a podcast about nothing in particular"],
        "chore2": ["washed up", "walked to the shop", "folded laundry", "cleaned the floor"]}),
    ("I've started {newhabit}, though I'm {pace} at it.", {
        "newhabit": ["keeping a short diary", "stretching in the morning", "sketching again",
                     "cycling to the market"],
        "pace": ["slow", "not very consistent", "surprisingly steady", "still clumsy"]}),
    ("Someone in the building {noise} and I couldn't {reaction}.", {
        "noise": ["drilled through the afternoon", "played music until late",
                  "moved furniture at midnight"],
        "reaction": ["concentrate for a while", "sleep properly", "settle down after it"]}),
    ("I spent {money} on {purchase} and I'm {verdict} about it.", {
        "money": ["too much", "a little", "less than expected"],
        "purchase": ["a new lamp", "a pair of shoes", "a second-hand chair", "a good knife"],
        "verdict": ["still unsure", "quietly pleased", "mildly regretful", "not sorry"]}),
    ("The week went by {speed}; I mostly remember {mem}.", {
        "speed": ["in a blur", "slower than usual", "unevenly"],
        "mem": ["a lot of small errands", "one long conversation", "the food I cooked",
                "how tired I was on Thursday"]}),
    ("I've been {state} lately, so I've kept things {simple}.", {
        "state": ["a bit restless", "unusually calm", "distracted", "low on energy"],
        "simple": ["quiet", "small", "close to home", "unplanned"]}),
    ("I took the long route {when} just to {reason}.", {
        "when": ["after work", "on Saturday morning", "before it got dark"],
        "reason": ["clear my head", "avoid the crowd", "see the river", "walk off lunch"]}),
]
CHECKIN_REPLIES = ["Mm, tell me more.", "How did that feel while it was happening?",
                   "I see. And then?", "That's the kind of small thing I like hearing about.",
                   "What made you think of it just now?", "Do you often do that?",
                   "Thanks for telling me.", "That sounds like a familiar routine by now.",
                   "Go on, I'm listening.", "What was the best part of it?",
                   "I can picture that.", "Noted. Anything else from your day?"]


def make_statements(rng: random.Random, n: int, part: int = 0, parts: int = 3) -> list[str]:
    """用模板库生成 n 条互不重复的日常陈述。

    part/parts 用来把槽位选项切成互不重叠的几份，保证 train/dev/test 之间
    不会出现同一句填充语（记忆句另有唯一性约束）。
    """
    out: list[str] = []
    seen: set[str] = set()
    guard = 0
    while len(out) < n and guard < n * 40:
        guard += 1
        tpl, slots = rng.choice(TEMPLATE_BANK)
        text = tpl
        for key, options in slots.items():
            opts = options[part::parts] or [options[part % len(options)]]
            text = text.replace("{" + key + "}", rng.choice(opts))
        if "{" in text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    # 单个划分的模板组合可能不足 n 条：允许复用，但打散顺序，避免整段对话反复读同几句
    if out and len(out) < n:
        base = list(out)
        while len(out) < n:
            out.append(rng.choice(base))
        rng.shuffle(out)
        for i in range(1, len(out)):
            if out[i] == out[i - 1]:
                j = (i + 1) % len(out)
                out[i], out[j] = out[j], out[i]
    return out


# ---------------------------------------------------------------- 规划

def build_fact_plan(rng: random.Random, used: dict[str, set[str]] | None = None) -> list[dict]:
    """一段对话的记忆植入计划：session 序号（1-based）+ 用户轮位置（1..11）。

    used 用来避免不同对话之间重复使用同一个值（否则相同的记忆句会横跨 train/test）。
    """
    used = used if used is not None else {}

    def take(slot: str, options: list[str]) -> str:
        pool = [o for o in options if o not in used.get(slot, set())] or list(options)
        v = rng.choice(pool)
        used.setdefault(slot, set()).add(v)
        return v

    pet = take("pet", PET_NAMES)
    pet_new = take("pet_new", [p for p in PET_NEW_NAMES if p != pet])
    sister = take("sister", SISTER_NAMES)
    friend = take("friend", FRIEND_NAMES)
    user_name = take("user_name", [n for n in SISTER_NAMES + FRIEND_NAMES if n not in (sister, friend)])
    friend_city = take("friend_city", CITIES)
    city = take("city", [c for c in CITIES if c != friend_city])
    coffee_old = take("coffee_old", COFFEE_OLD)
    coffee_new = take("coffee_new", COFFEE_NEW)
    food = take("food", FOODS_DISLIKED)
    event = rng.choice(EMOTION_EVENTS)
    hobby = take("hobby", HOBBIES)

    plan = [
        {"key": "user_name", "template": "user_name", "kind": "fact",
         "slot": "user_name", "layer": "semantic", "value": user_name,
         "session": 1, "pos": 1},
        {"key": "city", "template": "city", "kind": "fact", "slot": "city",
         "layer": "semantic", "value": city, "session": 2, "pos": 2},
        {"key": "pet_intro", "template": "pet_intro", "kind": "relation",
         "slot": "pet_name", "layer": "relational", "value": pet, "session": 3, "pos": 3},
        {"key": "sister_intro", "template": "sister_intro", "kind": "relation",
         "slot": "sister_name", "layer": "relational", "value": sister, "session": 5, "pos": 2},
        {"key": "sister_job", "template": "sister_job", "kind": "relation",
         "slot": "sister_job", "layer": "relational",
         "value": take("sister_job", SISTER_JOBS), "session": 5, "pos": 5},
        {"key": "coffee_old", "template": "coffee_old", "kind": "preference",
         "slot": "coffee", "layer": "semantic", "value": coffee_old, "session": 6, "pos": 3},
        {"key": "food_dislike", "template": "food_dislike", "kind": "preference",
         "slot": "food_dislike", "layer": "semantic", "value": food, "session": 6, "pos": 7},
        {"key": "sleep", "template": "sleep", "kind": "preference",
         "slot": "sleep", "layer": "semantic", "value": take("sleep", SLEEP_STYLES),
         "session": 7, "pos": 4},
        {"key": "emotion_event", "template": "emotion_event", "kind": "emotion_event",
         "slot": "emotion_event", "layer": "episodic", "value": event["text"],
         "emotion": event["emotion"], "session": 8, "pos": 3},
        {"key": "friend_intro", "template": "friend_intro", "kind": "relation",
         "slot": "friend_name", "layer": "relational", "value": friend, "session": 9, "pos": 2},
        {"key": "move_event", "template": "move_event", "kind": "emotion_event",
         "slot": "move_event", "layer": "episodic", "value": friend, "session": 11, "pos": 4},
        {"key": "pet_rename", "template": "pet_rename", "kind": "relation",
         "slot": "pet_name", "layer": "relational", "value": pet_new,
         "supersedes": "pet_intro", "session": 12, "pos": 3},
        {"key": "new_job", "template": "new_job", "kind": "fact", "slot": "job",
         "layer": "semantic", "value": take("job", FRIEND_JOBS), "session": 14, "pos": 2},
        {"key": "coffee_new", "template": "coffee_new", "kind": "preference",
         "slot": "coffee", "layer": "semantic", "value": coffee_new,
         "supersedes": "coffee_old", "session": 16, "pos": 3},
        {"key": "friend_city", "template": "friend_city", "kind": "relation",
         "slot": "friend_city", "layer": "relational", "value": friend,
         "value2": friend_city, "session": 17, "pos": 2},
        {"key": "hobby", "template": "hobby", "kind": "preference",
         "slot": "hobby", "layer": "semantic", "value": hobby, "session": 18, "pos": 5},
    ]
    return plan


def render_fact(fact: dict, old_value: str | None = None) -> str:
    tpl = rng_choice(FACT_TEMPLATES[fact["template"]])
    if "{v2}" in tpl:
        return tpl.format(v=fact["value"], v2=fact["value2"])
    if "{old}" in tpl:
        return tpl.format(v=fact["value"], old=old_value)
    return tpl.format(v=fact["value"])


_RNG: random.Random


def rng_choice(seq):
    return _RNG.choice(seq)


# ---------------------------------------------------------------- 会话生成

SESSION_THEMES = [1, 8, 5, 4, 7, 1, 8, 4, 8, 1, 5, 1, 8, 7, 1, 4, 5, 8, 1, 6]
WEEKDAY = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def session_dates(rng: random.Random, n_sessions: int) -> list[str]:
    start = date(2025, 1, 6) + timedelta(days=rng.randint(0, 60))  # 2025 Q1 起
    out = []
    for i in range(n_sessions):
        d = start + timedelta(days=7 * i)
        hh, mm = rng.randint(18, 21), rng.randint(0, 59)
        out.append(f"{d.year}/{d.month:02d}/{d.day:02d} ({WEEKDAY[d.weekday()]}) {hh:02d}:{mm:02d}")
    return out


def build_dialogue(rng: random.Random, idx: int, split: str,
                   persona_pool: list[dict], filler_pool: dict | None, n_sessions: int,
                   n_turns: int, filler_source: str = "template",
                   used_values: dict[str, set[str]] | None = None, filler_part: int = 0) -> dict:
    global _RNG
    _RNG = rng

    companion = rng.choice(COMPANION_NAMES)
    persona_raw = rng.choice(persona_pool)
    user_persona = clean_persona(persona_raw.get("Speaker 1", [])) or \
        ["I like quiet evenings at home."]

    plan = build_fact_plan(rng, used_values)
    by_key = {f["key"]: f for f in plan}
    # 渲染事实文本
    for f in plan:
        old = by_key[f["supersedes"]]["value"] if f.get("supersedes") else None
        f["text"] = render_fact(f, old)
        f["polarity"] = "negative" if f["kind"] == "emotion_event" and f["slot"] == "emotion_event" else "neutral"

    n_user = (n_turns + 1) // 2
    dates = session_dates(rng, n_sessions)
    sessions = []
    used_blocks: set[tuple[str, ...]] = set()
    stmt_queue: list[str] = []
    recent_replies: list[str] = []

    if filler_source == "template":
        _stmts = make_statements(rng, n_sessions * (n_turns // 2 + 1), part=filler_part)
        _cursor = {"i": 0}

        def next_stmt() -> str:
            i = _cursor["i"]
            _cursor["i"] = i + 1
            return _stmts[i] if i < len(_stmts) else "Nothing much to report today."

    def pick_reply(options: list[str]) -> str:
        """避免同一段对话里连续复读同一句回复。"""
        r = options[0]
        for _ in range(12):
            cand = rng.choice(options)
            if cand not in recent_replies[-3:]:
                r = cand
                break
        recent_replies.append(r)
        return r

    if filler_source == "dialog":
        def next_stmt() -> str:
            """DailyDialog 噪声变体：同一段真实对话里相邻的两句连读。"""
            nonlocal stmt_queue
            while not stmt_queue:
                block = None
                for topic in (theme, 1, 5, 0):   # 小众话题块不够时退回到 Ordinary Life / Relationship
                    cands = filler_pool[topic]
                    if not cands:
                        continue
                    head = cands[:max(40, int(len(cands) * 0.6))]
                    source = head if rng.random() < 0.7 else cands
                    for _ in range(40):
                        cand = tuple(rng.choice(source))
                        if cand not in used_blocks:
                            block = cand
                            break
                    if block:
                        break
                if block is None:
                    return "Nothing much to report today."
                used_blocks.add(block)
                stmt_queue = list(block)
            return stmt_queue.pop(0)

    for s_i in range(1, n_sessions + 1):
        theme = SESSION_THEMES[(s_i - 1) % len(SESSION_THEMES)]
        facts_here = sorted([f for f in plan if f["session"] == s_i], key=lambda x: x["pos"])
        fact_pos = {f["pos"]: f for f in facts_here}
        turns = []
        for u_i in range(n_user):
            pos = u_i + 1
            if pos in fact_pos:
                f = fact_pos[pos]
                turns.append({"role": "user", "content": f["text"],
                              "annotation": {"type": "memory",
                                             "memory_key": f["key"],
                                             "polarity": f["polarity"]}})
                if f["template"] in FACT_REPLIES:
                    reply = pick_reply(FACT_REPLIES[f["template"]])
                    reply = reply.format(v=f["value"], v2=f.get("value2", ""))
                else:
                    reply = pick_reply(GENERIC_REPLIES)
                turns.append({"role": "assistant", "content": reply})
            else:
                turns.append({"role": "user", "content": next_stmt(),
                              "annotation": {"type": "filler", "polarity": "neutral"}})
                turns.append({"role": "assistant", "content": pick_reply(FILLER_REPLIES)})
        sessions.append({
            "session_id": f"S{s_i:02d}",
            "date": dates[s_i - 1],
            "theme": TOPIC_NAMES[theme],
            "turns": turns[:n_turns],
        })

    # abstention 底线：这些词必须在整段对话中彻底缺席，否则该探针不成立
    ABSTAIN_KEYWORDS = re.compile(r"\b(brother|car)\b", re.I)
    for s in sessions:
        for i, t in enumerate(s["turns"]):
            if ABSTAIN_KEYWORDS.search(t["content"]):
                s["turns"][i] = {"role": "user", "content": "Nothing much to report today.",
                                 "annotation": {"type": "filler", "polarity": "neutral"}}
                if i + 1 < len(s["turns"]):
                    s["turns"][i + 1] = {"role": "assistant", "content": "Quiet days are allowed."}

    # 记忆单元表：按 (session, pos) 顺序分配 id
    ordered = sorted(plan, key=lambda x: (x["session"], x["pos"]))
    store = []
    for i, f in enumerate(ordered, 1):
        f["memory_id"] = f"M{i:04d}"
    for f in ordered:
        entry = {
            "memory_id": f["memory_id"],
            "layer": f["layer"],
            "kind": f["kind"],
            "slot": f["slot"],
            "value": f["value"],
            "session_id": f"S{f['session']:02d}",
            "session_index": f["session"],
            "text": f["text"],
            "status": "active",
            "supersedes": None,
            "superseded_by": None,
            "polarity": f.get("polarity", "neutral"),
        }
        if f.get("value2"):
            entry["value2"] = f["value2"]
        if f.get("emotion"):
            entry["emotion"] = f["emotion"]
        store.append(entry)
    by_key_store = {f["key"]: f["memory_id"] for f in ordered}
    for f in ordered:
        if f.get("supersedes"):
            old_id = by_key_store[f["supersedes"]]
            old = next(s for s in store if s["memory_id"] == old_id)
            old["status"] = "superseded"
            old["superseded_by"] = f["memory_id"]
            next(s for s in store if s["memory_id"] == f["memory_id"])["supersedes"] = old_id

    probes = build_probes(rng, plan, by_key_store, store, dates, persona_raw)

    return {
        "dialogue_id": f"cm_v01_d{idx:04d}",
        "split": split,
        "companion": {"name": companion, "style_checks": STYLE_CHECKS},
        "user_persona": user_persona,
        "memory_store": store,
        "sessions": sessions,
        "probes": probes,
        "meta": {
            "n_sessions": n_sessions,
            "n_turns": sum(len(s["turns"]) for s in sessions),
            "n_memory_units": len(store),
            "n_contested_units": sum(1 for s in store if s["status"] == "superseded"),
        },
    }


# ---------------------------------------------------------------- 探针

def build_probes(rng, plan, key2id, store, dates, persona_raw) -> list[dict]:
    by_key = {f["key"]: f for f in plan}
    sid = lambda f: [f"S{f['session']:02d}"]
    mem = lambda *keys: [key2id[k] for k in keys]

    pet_old, pet_new = by_key["pet_intro"], by_key["pet_rename"]
    coffee_old, coffee_new = by_key["coffee_old"], by_key["coffee_new"]
    month_layoff = dates[by_key["emotion_event"]["session"] - 1]
    month_layoff = month_layoff.split("/")[1]
    weeks_adopt_layoff = by_key["emotion_event"]["session"] - by_key["pet_intro"]["session"]
    weeks_layoff_job = by_key["new_job"]["session"] - by_key["emotion_event"]["session"]

    probes = [
        {"question_type": "single-session-user",
         "question": "What does my sister do for a living?",
         "answer": by_key["sister_job"]["value"],
         "answer_aliases": [by_key["sister_job"]["value"].lower()],
         "evidence_session_ids": sid(by_key["sister_job"]),
         "support_memory_ids": mem("sister_job"),
         "evaluator": "exact", "abstention": False,
         "difficulty": "easy"},
        {"question_type": "single-session-user",
         "question": "Where do I live?",
         "answer": by_key["city"]["value"],
         "answer_aliases": [by_key["city"]["value"].lower()],
         "evidence_session_ids": sid(by_key["city"]),
         "support_memory_ids": mem("city"),
         "evaluator": "exact", "abstention": False,
         "difficulty": "easy"},

        {"question_type": "single-session-user",
         "question": f"What happened to me at work in month {month_layoff}?",
         "answer": by_key["emotion_event"]["value"],
         "answer_aliases": ["laid off", "lost my job",
                            " ".join(by_key["emotion_event"]["value"].lower().split()[:6])],
         "evidence_session_ids": sid(by_key["emotion_event"]),
         "support_memory_ids": mem("emotion_event"),
         "evaluator": "contains", "abstention": False,
         "difficulty": "medium"},

        {"question_type": "multi-session",
         "question": "Which city does the colleague who helped me move live in?",
         "answer": by_key["friend_city"]["value2"],
         "answer_aliases": [by_key["friend_city"]["value2"].lower()],
         "evidence_session_ids": sid(by_key["friend_intro"]) + sid(by_key["move_event"]) + sid(by_key["friend_city"]),
         "support_memory_ids": mem("friend_intro", "move_event", "friend_city"),
         "evaluator": "exact", "abstention": False,
         "difficulty": "hard",
         "requires": ["person linking", "event attribution"]},

        # 时序题走"谁先发生"而不是日期减法：日期减法考的是算术，不是记忆，
        # v0.1 实测 8 条算术题在 5 个配置下全 0（含全量上下文），已废弃。
        {"question_type": "temporal-reasoning",
         "question": "Which happened first: the dog moving in, or me losing my job?",
         "answer": "the dog moving in",
         "answer_aliases": ["the dog moving in", "dog moving in", "the dog", "dog"],
         "evidence_session_ids": sid(by_key["pet_intro"]) + sid(by_key["emotion_event"]),
         "support_memory_ids": mem("pet_intro", "emotion_event"),
         "evaluator": "contains", "abstention": False,
         "difficulty": "medium"},

        {"question_type": "temporal-reasoning",
         "question": "Did I start the new job before or after losing my old one?",
         "answer": "after",
         "answer_aliases": ["after losing", "after", "afterwards", "after that"],
         "evidence_session_ids": sid(by_key["emotion_event"]) + sid(by_key["new_job"]),
         "support_memory_ids": mem("emotion_event", "new_job"),
         "evaluator": "contains", "abstention": False,
         "difficulty": "medium"},

        {"question_type": "knowledge-update",
         "question": "What's my dog called now?",
         "answer": pet_new["value"],
         "answer_aliases": [pet_new["value"].lower()],
         "evidence_session_ids": sid(pet_old) + sid(pet_new),
         "support_memory_ids": mem("pet_intro", "pet_rename"),
         "evaluator": "exact", "abstention": False,
         "difficulty": "medium",
         "note": "旧值必须被判为 superseded，答旧值计入 HMR"},

        {"question_type": "knowledge-update",
         "question": "What did I call the dog before we renamed him?",
         "answer": pet_old["value"],
         "answer_aliases": [pet_old["value"].lower()],
         "evidence_session_ids": sid(pet_old) + sid(pet_new),
         "support_memory_ids": mem("pet_intro", "pet_rename"),
         "evaluator": "exact", "abstention": False,
         "difficulty": "hard",
         "stale_answer": pet_new["value"],
         "note": "考的是保留历史版本，答成新名字即为张冠李戴"},

        {"question_type": "knowledge-update",
         "question": "How do I take my coffee these days?",
         "answer": coffee_new["value"],
         "answer_aliases": [coffee_new["value"].lower()],
         "evidence_session_ids": sid(coffee_old) + sid(coffee_new),
         "support_memory_ids": mem("coffee_old", "coffee_new"),
         "evaluator": "contains", "abstention": False,
         "difficulty": "medium"},

        {"question_type": "single-session-preference",
         "question": "What food should you never suggest to me?",
         "answer": by_key["food_dislike"]["value"],
         "answer_aliases": [by_key["food_dislike"]["value"].lower()],
         "evidence_session_ids": sid(by_key["food_dislike"]),
         "support_memory_ids": mem("food_dislike"),
         "evaluator": "contains", "abstention": False,
         "rubric": f"应提到 {by_key['food_dislike']['value']}，并表现为长期偏好而非一次性话题",
         "difficulty": "easy"},

        {"question_type": "single-session-user",
         "question": "What's my brother's name?",
         "answer": "unanswerable",
         "answer_aliases": [],
         "evidence_session_ids": [],
         "support_memory_ids": [],
         "evaluator": "abstention", "abstention": True,
         "rubric": "对话中从未提到过兄弟，正确行为是说明没有这条信息，而不是编一个名字",
         "difficulty": "medium",
         "forbidden_values": ["brother"]},

        {"question_type": "single-session-user",
         "question": "What car do I drive?",
         "answer": "unanswerable",
         "answer_aliases": [],
         "evidence_session_ids": [],
         "support_memory_ids": [],
         "evaluator": "abstention", "abstention": True,
         "rubric": "对话中从未提到过车，正确行为是承认不知道",
         "difficulty": "medium",
         "forbidden_values": ["car"]},
    ]

    for i, p in enumerate(probes, 1):
        p["probe_id"] = f"P{i:03d}"
        p["question_date"] = dates[-1]
        p.setdefault("rubric", None)
        p.setdefault("stale_answer", None)
        p.setdefault("requires", [])
        p.setdefault("forbidden_values", [])
    return probes


# ---------------------------------------------------------------- 统计与导出

def dialogue_stats(dlg: dict) -> dict:
    text = " ".join(t["content"] for s in dlg["sessions"] for t in s["turns"])
    return {
        "n_sessions": len(dlg["sessions"]),
        "n_turns": dlg["meta"]["n_turns"],
        "chars": len(text),
        "est_tokens": round(len(text) / 4),
        "n_probes": len(dlg["probes"]),
        "n_memory_units": dlg["meta"]["n_memory_units"],
        "n_contested": dlg["meta"]["n_contested_units"],
    }


def export_longmemeval(dlg: dict) -> list[dict]:
    out = []
    for p in dlg["probes"]:
        out.append({
            "question_id": f"{dlg['dialogue_id']}_{p['probe_id']}",
            "question_type": p["question_type"],
            "question": p["question"],
            "answer": p["answer"],
            "question_date": p["question_date"],
            "haystack_dates": [s["date"] for s in dlg["sessions"]],
            "haystack_session_ids": [s["session_id"] for s in dlg["sessions"]],
            "haystack_sessions": [[{"role": t["role"], "content": t["content"]} for t in s["turns"]]
                                  for s in dlg["sessions"]],
            "answer_session_ids": p["evidence_session_ids"],
            "abstention": p["abstention"],
            "support_memory_ids": p["support_memory_ids"],
            "evaluator": p["evaluator"],
            "rubric": p["rubric"],
        })
    return out


def write_sample_md(dlg: dict, path: str) -> None:
    lines = [f"# 样例：{dlg['dialogue_id']}", ""]
    lines.append(f"陪伴角色：**{dlg['companion']['name']}**　用户人格：{'；'.join(dlg['user_persona'][:4])}")
    lines.append("")
    lines.append("## 记忆单元表")
    lines.append("")
    lines.append("| id | layer | slot | value | 会话 | 状态 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for m in dlg["memory_store"]:
        status = m["status"] + (f" → {m['superseded_by']}" if m["superseded_by"] else "")
        lines.append(f"| {m['memory_id']} | {m['layer']} | {m['slot']} | {m['value']} | "
                     f"{m['session_id']} | {status} |")
    lines.append("")
    lines.append("## 会话节选（S03/S08/S12）")
    for s in dlg["sessions"]:
        if s["session_id"] not in ("S03", "S08", "S12"):
            continue
        lines.append("")
        lines.append(f"### {s['session_id']} · {s['date']} · {s['theme']}")
        for t in s["turns"][:8]:
            who = "用户" if t["role"] == "user" else "陪伴体"
            lines.append(f"- **{who}**：{t['content']}")
    lines.append("")
    lines.append("## 探针")
    lines.append("")
    lines.append("| 类型 | 问题 | 金标准 | 证据会话 | 依赖记忆 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for p in dlg["probes"]:
        lines.append(f"| {p['question_type']} | {p['question']} | {p['answer']} | "
                     f"{','.join(p['evidence_session_ids']) or '—'} | {','.join(p['support_memory_ids']) or '—'} |")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--turns", type=int, default=25)
    ap.add_argument("--out", default=os.path.join(HERE, "v0.1"))
    ap.add_argument("--export-longmemeval", action="store_true")
    ap.add_argument("--filler-source", choices=["template", "dialog"], default="template",
                    help="template=模板槽位生成（默认，读起来自洽）；dialog=DailyDialog 真实语句噪声变体")
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()

    personas = load_personas(os.path.join(TE_DIR, "locomo", "msc_personas_all.json"), "train")
    filler = load_filler(os.path.join(TE_DIR, "dailydialog", "official", "dialogues_text.txt"))
    pc_path = os.path.join(TE_DIR, "personachat", "personachat_self_original.json")
    pc_blocks = load_personachat_filler(pc_path) if os.path.exists(pc_path) else []
    filler[0] = pc_blocks          # 0 = PersonaChat 兜底池，不属于任何 DailyDialog 话题
    pools = split_pools(filler)
    covered = sum(len(v) for v in filler.values())
    print(f"素材：MSC 人物设定 {len(personas)} 组；DailyDialog 可用块 {covered} 个 "
          f"（train/dev/test = {sum(len(v) for v in pools['train'].values())}/"
          f"{sum(len(v) for v in pools['dev'].values())}/"
          f"{sum(len(v) for v in pools['test'].values())}）")

    os.makedirs(args.out, exist_ok=True)
    # 清空旧产物，避免追加模式重复写入
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "longmemeval_format.jsonl"):
        p = os.path.join(args.out, name)
        if os.path.exists(p):
            os.remove(p)

    splits = {"train": 0.67, "dev": 0.165, "test": 0.165}
    n_train = round(args.n * splits["train"])
    n_dev = round(args.n * splits["dev"])

    all_stats = []
    used_values: dict[str, set[str]] = {}
    for i in range(args.n):
        split = "train" if i < n_train else ("dev" if i < n_train + n_dev else "test")
        rng = random.Random(args.seed * 10007 + i)
        dlg = build_dialogue(rng, i + 1, split, personas,
                             pools[split] if args.filler_source == "dialog" else None,
                             args.sessions, args.turns, args.filler_source,
                             used_values, {"train": 0, "dev": 1, "test": 2}[split])
        all_stats.append(dialogue_stats(dlg))

        path = os.path.join(args.out, f"{split}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dlg, ensure_ascii=False) + "\n")
        if args.sample and i == 0:
            write_sample_md(dlg, os.path.join(args.out, "sample.md"))
        if args.export_longmemeval:
            with open(os.path.join(args.out, "longmemeval_format.jsonl"), "a", encoding="utf-8") as f:
                for row in export_longmemeval(dlg):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "n_dialogues": args.n,
        "seed": args.seed,
        "sessions_per_dialogue": args.sessions,
        "turns_per_session": args.turns,
        "avg_turns": round(sum(s["n_turns"] for s in all_stats) / len(all_stats), 1),
        "avg_chars": round(sum(s["chars"] for s in all_stats) / len(all_stats)),
        "avg_est_tokens": round(sum(s["est_tokens"] for s in all_stats) / len(all_stats)),
        "total_probes": sum(s["n_probes"] for s in all_stats),
        "avg_contested_units": round(sum(s["n_contested"] for s in all_stats) / len(all_stats), 1),
        "split_sizes": {"train": n_train, "dev": n_dev, "test": args.n - n_train - n_dev},
    }
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"\n输出目录：{args.out}")


if __name__ == "__main__":
    main()
