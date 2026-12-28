"""Small, closed vocabulary for unattended writes and category-based sharing."""

import re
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


def immediate(text):
    """Whole utterances only. Destructive operations are never inferred by the model."""
    clean = text.strip(" 。！!，").replace(" ", "")
    forget = re.fullmatch(r"(?:请)?忘掉(?:我)?(?:之前的|的)?(.+?)(?:偏好)?", clean)
    if forget and forget[1] in SLOTS:
        return "forget", SLOTS[forget[1]], ""
    deny = re.fullmatch(r"我(?:根本)?没说过我喜欢(?:用)?([a-zA-Z+#]+)(?:写后端|开发后端)?", clean)
    if deny and canonical(BACKEND, deny[1]):
        return "deny", BACKEND, canonical(BACKEND, deny[1])
    correction = clean.startswith(("你记错了，", "更正，"))
    clean = re.sub(r"^(?:你记错了，|更正，|请记住[，,]?|记住[，,]?)", "", clean)
    prefix = r"(?:以后|从现在开始|今后|我喜欢|我希望|我偏好)(?:都)?(?:请)?(?:你)?"
    style = re.fullmatch(prefix + r"(?:回答我?|回复我?)?(先给结论|先讲过程|简洁|简单|简短|详细)(?:一点|点)?(?:，不要啰嗦)?", clean)
    if style:
        value = style[1]
        key = "reply.structure" if value.startswith("先") else "reply.verbosity"
        if value in ("简单", "简短"):
            value = "简洁"
    else:
        language = re.fullmatch(prefix + r"(?:用)?(中文|英文)(?:回答|回复)", clean)
        backend = re.fullmatch(r"(?:我(?:现在)?(?:比较|更|一般|还是)?(?:喜欢|偏好)|以后默认|我一般)用?([a-zA-Z+#、和]+)(?:写|开发)后端", clean)
        if language:
            key, value = "reply.language", language[1]
        elif backend:
            key, value = BACKEND, canonical(BACKEND, backend[1].replace("和", "、"))
            if not value:
                return None
        else:
            return None
    return "correct" if correction else "save", key, value


def grounded(candidate, text):
    """Validate evidence and closed values. Interpreting intent is still a soft judgment."""
    key = candidate.slot_key
    value = canonical(key, candidate.value)
    if not value or candidate.quote not in text or re.search(
        r"这次|本次|今天|暂时|假如|假设|如果|朋友|别人|项目|同事|引用|不要|不喜欢|不想|不是|不用|没说|忘掉|密码|密钥|验证码|[“”「」?？]", text
    ):
        return False
    if candidate.assertion_type == "explicit" and re.search(r"可能|考虑|试试|也许|打算|还没决定", text):
        return False
    quote = candidate.quote.casefold().replace(" ", "")
    return (any(word in text for word in ("我", "以后", "最近", "偏好"))
            and (key != BACKEND or "后端" in text)
            and all(part.casefold().replace(" ", "") in quote for part in value.split("、")))
