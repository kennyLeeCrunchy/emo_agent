"""Small, closed vocabulary for unattended writes and category-based sharing."""

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, StrictBool, StrictInt

from backend.personal_memory import Input, Problem


class Settings(Input):
    auto_save: StrictBool = False
    cloud_reply: StrictBool = False
    cloud_development: StrictBool = False
    revision: StrictInt = Field(default=0, ge=0)


class Candidate(Input):
    message_id: StrictInt = Field(gt=0, lt=2**63)
    quote: str = Field(min_length=1, max_length=500)
    slot_key: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=100)
    sensitivity: Literal["normal"]
    assertion_type: Literal["explicit", "tentative"] = "explicit"


BACKEND = "development.backend_language"
LANGUAGES = ("Python", "Rust", "Go", "Java", "TypeScript", "C++", "C#")
VALUES = {
    "reply.structure": ("先给结论", "先讲过程"),
    "reply.verbosity": ("简洁", "详细"),
    "reply.language": ("中文", "英文"),
    BACKEND: LANGUAGES,
    "development.preferred_editor": ("VS Code", "Vim", "PyCharm", "Cursor"),
    "career.preferred_role": ("AI 产品经理", "AI 应用开发", "TPM"),
    "career.current_goal": ("准备秋招", "准备面试"),
}
# A model cannot choose an authorization category or export arbitrary text.
CATEGORIES = {key: key.split(".")[0] for key in VALUES if not key.startswith("career.")}
SLOTS = {"回答顺序": "reply.structure", "回答长短": "reply.verbosity", "回答语言": "reply.language",
         "后端语言": BACKEND, "编辑器": "development.preferred_editor", "求职计划": "career.current_goal"}


def canonical(key, value):
    if key not in VALUES:
        return None
    parts = value.split("、") if key == BACKEND else [value]
    matched = [v for v in VALUES[key] if v.casefold() in {p.casefold() for p in parts}]
    if len(matched) == len(parts):
        return "、".join(matched)
    return None


def settings(db, user):
    row = db.execute("SELECT * FROM memory_settings WHERE user_id=?", (user,)).fetchone()
    if not row:
        return Settings(), 0
    return Settings(auto_save=bool(row["auto_save"]), cloud_reply=bool(row["cloud_reply"]),
                    cloud_development=bool(row["cloud_development"]), revision=row["revision"]), row["enabled_after"]


def update_settings(store, user, new):
    with store.transaction():
        current, cutoff = settings(store.db, user)
        if current.revision != new.revision:
            raise Problem(409, "settings_changed")
        if current.auto_save != new.auto_save:
            cutoff = store.db.execute("SELECT coalesce(max(id),0) FROM messages").fetchone()[0]
            store.db.execute("DELETE FROM memory_extraction_progress WHERE user_id=?", (user,))
        store.db.execute(
            "INSERT OR REPLACE INTO memory_settings VALUES (?,?,?,?,?,?)",
            (user, new.auto_save, new.cloud_reply, new.cloud_development, cutoff, new.revision + 1),
        )
        return settings(store.db, user)[0]


def cloud_allowed(row, policy, legacy):
    if row["scope"] != "global" or row["kind"] != "preference" or row["assertion_type"] == "tentative":
        return False
    key = row["slot_key"]
    category = CATEGORIES.get(key)
    if category and policy.revision:
        return (getattr(policy, "cloud_" + category)
                and canonical(key, row["content"]) == row["content"])
    # Legacy opt-in never authorizes automatic entries.
    return legacy and row["decision_by"] == "user" and not policy.revision


SUMMARY_INSTRUCTION = """
另附 memory_candidates 数组（没有则 []，最多 8 条）。只取本批标为可提取的 user 原话中明确的本人普通偏好或阶段目标。
每项只含 message_id（整数）、quote（连续原文）、slot_key、value、sensitivity（normal）、assertion_type（explicit 或 tentative）。
忽略引用、推测、敏感或不确定风险、他人、仅本次的要求和项目决定。多种后端语言用顿号连接。不得从旧摘要推断。
允许键和值：""" + str(VALUES)


@dataclass(frozen=True)
class PreferenceChange:
    action: Literal["save", "add", "correct", "deny", "forget"]
    key: str
    value: str
    previous: str | None = None


_FUTURE = r"(?:以后|今后|往后|从今往后|从现在(?:开始|起))"
_SWITCH = r"(?:改用|改成|改为|换成|换用|切换到)"
_LANG = "(?:" + "|".join(re.escape(name) for name in LANGUAGES) + ")"
_REPLY = r"(?:回答|回复|答复)"


def _backend_change(clean, correction):
    # Only the complete utterance can supply the old and new value.
    transition = re.fullmatch(
        rf"(?:我的?后端(?:语言)?从({_LANG})|我以前用({_LANG})写后端，?现在)"
        rf"{_SWITCH}了?({_LANG})了?", clean, re.ASCII | re.IGNORECASE,
    )
    if transition:
        previous = canonical(BACKEND, transition[1] or transition[2])
        value = canonical(BACKEND, transition[3])
        return PreferenceChange("correct" if correction else "save", BACKEND, value, previous)

    add = re.fullmatch(rf"(?:我[也还]喜欢用({_LANG})写后端|后端语言再?加上({_LANG}))",
                       clean, re.ASCII | re.IGNORECASE)
    if add and not correction:
        value = canonical(BACKEND, add[1] or add[2])
        return PreferenceChange("add", BACKEND, value)

    # Normalise the two common word orders, keeping a clear backend anchor.
    switch = re.fullmatch(
        rf"(?:我(?:现在|已经)?{_SWITCH}({_LANG})(?:写|开发)后端"
        rf"|(?:后端我|我(?:写|做|的)?后端)(?:语言)?(?:已经|现在)?{_SWITCH}({_LANG})"
        rf"|{_FUTURE}，?我?(?:写|开发)?后端(?:语言)?(?:都|默认|就)?(?:用|{_SWITCH})({_LANG}))"
        rf"了?(?:，{_FUTURE}都用它)?", clean, re.ASCII | re.IGNORECASE,
    )
    if switch:
        value = canonical(BACKEND, next(x for x in switch.groups() if x))
    elif correction and (fixed := re.fullmatch(rf"我(?:写|的)?后端(?:语言)?(?:用的)?是({_LANG})",
                                              clean, re.ASCII | re.IGNORECASE)):
        value = canonical(BACKEND, fixed[1])
    else:
        preference = re.fullmatch(
            r"(?:我(?:现在)?(?:比较|更|一般|还是)?(?:喜欢|偏好)|以后默认|我一般)"
            r"用?([a-zA-Z+#、和]+)(?:写|开发)后端", clean
        )
        if not preference:
            return None
        value = canonical(BACKEND, preference[1].replace("和", "、"))
    return PreferenceChange("correct" if correction else "save", BACKEND, value) if value else None


def immediate(text):
    """Only act on a complete, scoped statement. Never infer the slot from recency."""
    clean = text.strip(" 。！!，").replace(" ", "").replace(",", "，")
    forget = re.fullmatch(r"(?:请)?忘掉(?:我)?(?:之前的|的)?(.+?)(?:偏好)?", clean)
    if forget and forget[1] in SLOTS:
        return PreferenceChange("forget", SLOTS[forget[1]], "")
    deny = re.fullmatch(r"我(?:根本)?没说过我喜欢(?:用)?([a-zA-Z+#]+)(?:写后端|开发后端)?", clean)
    if deny and canonical(BACKEND, deny[1]):
        return PreferenceChange("deny", BACKEND, canonical(BACKEND, deny[1]))
    correction = clean.startswith(("你记错了，", "更正一下，", "更正，"))
    clean = re.sub(r"^(?:你记错了，|更正(?:一下)?，|请?记住，?)", "", clean)
    clean = re.sub(r"(?:就好|就行)?吧$|(?:就好|就行)$", "", clean)
    if "后端" in clean:
        return _backend_change(clean, correction)

    action = "correct" if correction else "save"
    prefix = rf"(?:{_FUTURE}，?|我喜欢|我希望|我偏好)都?请?你?"
    language = re.fullmatch(
        prefix + rf"(?:(?:用|{_SWITCH})?(中文|英文){_REPLY}我?|{_REPLY}(?:用|{_SWITCH})(中文|英文))", clean
    )
    if language:
        return PreferenceChange(action, "reply.language", language[1] or language[2])
    style = re.fullmatch(
        prefix + rf"(?:{_REPLY}我?)?(?:尽量|改成|改为)?(.+?)"
        r"(?:一?[点些])?(?:，不要啰嗦|，?再解释(?:原因)?)?", clean
    )
    if not style:
        return None
    phrase = style[1]
    if phrase in ("简单", "短") and re.search(_REPLY, clean):
        phrase = "简洁"
    for key, aliases in _STYLE_EVIDENCE.items():
        for value, pattern in aliases.items():
            if pattern.fullmatch(phrase):
                return PreferenceChange(action, key, value)
    return None


# Match order explicitly: "先说过程再给结论" does not imply "先给结论".
_STYLE_EVIDENCE = {
    "reply.structure": {
        "先给结论": re.compile(r"先(?:给|说|讲|列|写)(?:出)?(?:结论|结果)|结论(?:先行|放(?:在|到)?(?:最前面?|开头|第一位))"),
        "先讲过程": re.compile(r"先(?:讲|说|解释|介绍)(?:过程|思路|步骤)|过程放(?:在|到)?(?:最前面?|开头|第一位)"),
    },
    "reply.verbosity": {
        "简洁": re.compile(r"简洁|简短|精简|简明|简练|(?:回答|答复|回复|解答)(?:再|更)?短一?[些点]"),
        "详细": re.compile(r"详细|详尽|具体一[些点]|展开讲"),
    },
}
_REPLY_TOPIC = re.compile(r"回答|答复|回复|解答|讲得|说得|解释|表述|交流|沟通|说话")
_UNSAFE_CONTEXT = re.compile(
    r"这次|这一次|这回|本次|今天|暂时|临时|假如|假设|如果|朋友|别人|项目|同事|老师|同学|老板"
    r"|引用|示例|举例|改写|翻译|转述|忘掉|密码|密钥|验证码|[“”「」‘’\"?？]"
    r"|不(?:要|喜欢|想|是|用|希望|偏好|习惯|需要|再|爱|愿意)|并不|没说|别记|无需|讨厌|反感"
)


def _literal_in_span(value, text, start, end):
    # Check boundaries in the source itself. A model can quote only "Go" from "Godot".
    name = r"\s*".join(re.escape(word) for word in value.split())
    left = r"(?<![a-z0-9_+#])" if value[0].isascii() else ""
    right = r"(?![a-z0-9_+#])" if value[-1].isascii() else ""
    pattern = left + name + right
    return any(start <= m.start() and m.end() <= end
               for m in re.finditer(pattern, text, re.IGNORECASE | re.ASCII))


def grounded_value(candidate, text):
    """Return a supported canonical value, or None. Never synthesize or rewrite a quote."""
    key = candidate.slot_key
    value = canonical(key, candidate.value)
    start = text.find(candidate.quote)
    if not value or start < 0:
        return None
    # Keep the original span exact. Check the entire utterance so a short quote
    # cannot hide negation, attribution to another person or a temporary exception.
    compact = re.sub(r"\s+", "", text)
    if _UNSAFE_CONTEXT.search(compact) or not re.search(r"我|以后|最近|偏好", compact):
        return None
    if candidate.assertion_type == "explicit" and re.search(r"可能|考虑|试试|也许|打算|还没决定", compact):
        return None
    if key in _STYLE_EVIDENCE:
        if re.search(r"以前|过去|曾经|原来|不|(?<!特)别(?!的)|没|[他她](?:说|想|希望|喜欢)", compact):
            return None
        if not re.search(r"喜欢|习惯|偏好|希望|倾向|偏爱|以后|今后|一贯|一直|每次|平时|通常", compact):
            return None
        if key == "reply.verbosity" and not _REPLY_TOPIC.search(compact):
            return None
        patterns = _STYLE_EVIDENCE[key]
        quote = re.sub(r"\s+", "", candidate.quote)
        if value not in patterns or not patterns[value].search(quote):
            return None
        if any(pattern.search(compact) for other, pattern in patterns.items() if other != value):
            return None
        return value
    if key == BACKEND and "后端" not in compact:
        return None
    if (key == "reply.language" and not _REPLY_TOPIC.search(compact)
            and not re.search(r"(?:说|用|偏好)(?:中|英)文", compact)):
        return None
    end = start + len(candidate.quote)
    return value if all(_literal_in_span(part, text, start, end) for part in value.split("、")) else None
