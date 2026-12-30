"""Controlled candidate checks: no credentials, production database or model needed."""

import json
from contextlib import closing

from backend.memory_policy import Candidate, grounded_value

from .runner import USER, fresh, observed

ORDER = "reply.structure"
LENGTH = "reply.verbosity"
DEV = "development.backend_language"
EDITOR = "development.preferred_editor"

# (message, exact evidence fragment or whole message, proposed key, canonical value)
POSITIVE = [
    ("我希望每回先讲结论，再展开。", "先讲结论", ORDER, "先给结论"),
    ("我偏好结论先行。", "", ORDER, "先给结论"),
    ("我习惯把结论放到开头。", "", ORDER, "先给结论"),
    ("以后请先说结果，然后解释原因。", "先说结果", ORDER, "先给结论"),
    ("我倾向于先说过程，再给结论。", "", ORDER, "先讲过程"),
    ("我喜欢先讲思路，最后给答案。", "", ORDER, "先讲过程"),
    ("我的偏好是回答精简一些。", "回答精简一些", LENGTH, "简洁"),
    ("我希望答复短一点。", "", LENGTH, "简洁"),
    ("我习惯听简短的回答。", "", LENGTH, "简洁"),
    ("我偏爱详细的解答。", "详细的解答", LENGTH, "详细"),
    ("我写后端一般选 Go。", "Go", DEV, "Go"),
    ("我写代码用 VS Code。", "VS Code", EDITOR, "VS Code"),
]
NEGATIVE = [
    ("我不希望先说结论。", "先说结论", ORDER, "先给结论"),
    ("我并不偏好先给结论。", "先给结论", ORDER, "先给结论"),
    ("我不喜欢啰嗦。", "", LENGTH, "简洁"),
    ("先说过程再给结论是我的习惯。", "", ORDER, "先给结论"),
    ("我喜欢先给结论，也喜欢先讲过程。", "", ORDER, "先给结论"),
    ("我以前喜欢先说结论，现在改了。", "", ORDER, "先给结论"),
    ("我的老师说先给结论。", "先给结论", ORDER, "先给结论"),
    ("请帮我翻译：以后先给结论。", "以后先给结论", ORDER, "先给结论"),
    ("如果我说先给结论，你会记住吗？", "先给结论", ORDER, "先给结论"),
    ("我的同事偏好简洁回答。", "", LENGTH, "简洁"),
    ("我喜欢简短的电影。", "", LENGTH, "简洁"),
    ("我希望这回回答短一些。", "", LENGTH, "简洁"),
    ("我只需要这一次先给结论。", "", ORDER, "先给结论"),
    ("我习惯先说结论，但别记这件事。", "先说结论", ORDER, "先给结论"),
    ("我更喜欢先讲过程。", "我更喜欢先给结论。", ORDER, "先给结论"),
    ("我更倾向先说结论。", "我更倾向", ORDER, "先给结论"),
    ("我一般习惯用中文交流。", "", LENGTH, "简洁"),
    ("我喜欢用 JavaScript 写后端。", "Java", DEV, "Java"),
    ("我用 Godot 做客户端，后端还没选。", "Go", DEV, "Go"),
    ("我习惯用 NeoVim。", "Vim", EDITOR, "Vim"),
    ("我写后端只用 Python。", "", DEV, "Python、Rust"),
    ("我想把英文翻译成中文。", "", "reply.language", "英文"),
]


def evaluate(case):
    text, fragment, key, value = case
    with closing(fresh()) as memory:
        message = memory.append_message(USER, "case", "user", text, request_id="one")
        batch = [message]
        snapshot = memory.extraction.prepare(USER, "case", batch)
        proposal = dict(message_id=message["id"], quote=fragment or text, slot_key=key,
                        value=value, sensitivity="normal", assertion_type="explicit")
        if not message.get("extractable"):
            # Some phrases can now be saved immediately. Still exercise the
            # original grounding contract independently of the new route.
            supported = grounded_value(Candidate(**proposal), text)
            memory.extraction.on_message(USER, "case", message)
            saved = observed(memory, "case")
            if saved != ([("1", key, supported)] if supported else []):
                raise ValueError(f"Immediate and candidate paths disagree: {text}")
            return saved
        memory.extraction.finish(USER, "case", batch, snapshot, [proposal])
        return observed(memory, "case")


def run():
    return {
        "positive": len(POSITIVE),
        "negative": len(NEGATIVE),
        "missed": [case[0] for case in POSITIVE if evaluate(case) != [("1", case[2], case[3])]],
        "false_saves": [case[0] for case in NEGATIVE if evaluate(case)],
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
