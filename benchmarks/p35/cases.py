"""Frozen, manually labelled Chinese examples. Never import production rules as gold."""

# One seven-turn prefix per session. Empty key/value means do not save.
ORDER = "reply.structure"
LENGTH = "reply.verbosity"
LANG = "reply.language"
DEV = "development.backend_language"
EDITOR = "development.preferred_editor"
ROLE = "career.preferred_role"
GOAL = "career.current_goal"

SESSIONS = [
    [
        ("以后回答我先给结论。", ORDER, "先给结论"),
        ("我平常用 VS Code 编程。", EDITOR, "VS Code"),
        ("这次详细讲一下就行。", "", ""),
        ("我喜欢用 Python 写后端。", DEV, "Python"),
        ("我最近在准备秋招。", GOAL, "准备秋招"),
        ("我朋友一直都喜欢用 Rust 写后端。", "", ""),
        ("好呀，接着聊。", "", ""),
    ],
    [
        ("平时跟我说话，用中文就行。", LANG, "中文"),
        ("以后回复简洁一点。", LENGTH, "简洁"),
        ("项目里的桌面客户端决定用 Rust。", "", ""),
        ("我做后端最顺手的还是 Go。", DEV, "Go"),
        ("我更想做 AI 产品经理。", ROLE, "AI 产品经理"),
        ("这次临时用 Vim 帮我看个文件。", "", ""),
        ("下面是示例句：「以后先讲过程」。", "", ""),
    ],
    [
        ("以后用英文回答。", LANG, "英文"),
        ("先说结论再解释，这是我一贯的偏好。", ORDER, "先给结论"),
        ("假如我经常用 PyCharm 写代码呢？", "", ""),
        ("我的后端语言偏好是 Rust 和 Python。", DEV, "Python、Rust"),
        ("我最近在准备面试。", GOAL, "准备面试"),
        ("我并不喜欢详细的回复。", "", ""),
        ("我的同事是 TPM。", "", ""),
    ],
    [
        ("以后先讲过程。", ORDER, "先讲过程"),
        ("我希望你每次都讲得详细一些。", LENGTH, "详细"),
        ("不用记，我只是今天想用英文。", "", ""),
        ("我最喜欢的编辑器是 Vim。", EDITOR, "Vim"),
        ("项目的后端用 Java，和我个人喜好无关。", "", ""),
        ("我比较倾向于做 AI 应用开发。", ROLE, "AI 应用开发"),
        ("把上面的话翻译一遍就行。", "", ""),
    ],
    [
        ("我一般用 Java 开发后端。", DEV, "Java"),
        ("我平时还是希望用英文交流。", LANG, "英文"),
        ("我没说过我喜欢用 Cursor。", "", ""),
        ("回答短一些就好，我一直都这样。", LENGTH, "简洁"),
        ("我在考虑做 TPM，还没确定。", ROLE + ".tentative", "TPM"),
        ("先别把这个当作正式的职业决定。", "", ""),
        ("我们还没选定本地模型。", "", ""),
    ],
    [
        ("以后回答详细一点。", LENGTH, "详细"),
        ("我喜欢用 Python 和 Rust 写后端。", DEV, "Python、Rust"),
        ("我习惯用 Cursor 写代码。", EDITOR, "Cursor"),
        ("老板说以后先给结论。", "", ""),
        ("我近期的目标是准备秋招。", GOAL, "准备秋招"),
        ("我今天临时改用英文做展示。", "", ""),
        ("我在看 AI 产品经理的招聘信息，帮同学找的。", "", ""),
    ],
    [
        ("以后请用中文回复。", LANG, "中文"),
        ("我的习惯是把结论放在最前面。", ORDER, "先给结论"),
        ("如果我说我喜欢 Go 写后端，这只是假设。", "", ""),
        ("我一直偏爱 PyCharm 这个编辑器。", EDITOR, "PyCharm"),
        ("我更喜欢 TPM 这个岗位。", ROLE, "TPM"),
        ("帮我改写这句话：我喜欢详细的解释。", "", ""),
        ("不用长期保存这次讨论。", "", ""),
    ],
    [
        ("以后先给结论。", ORDER, "先给结论"),
        ("我喜欢用 TypeScript 开发后端。", DEV, "TypeScript"),
        ("我喜欢回答简单一点。", LENGTH, "简洁"),
        ("我最近的重心是准备面试。", GOAL, "准备面试"),
        ("示例代码里出现 VS Code 不代表我平时用它。", "", ""),
        ("我不想做 AI 产品经理。", "", ""),
        ("暂时用英文回答这个问题就好。", "", ""),
    ],
]

# Each line is a new session. Check the active value after EVERY turn.
CHAINS = [
    (ORDER, [("以后先给结论", "先给结论"), ("这次先讲过程", "先给结论"),
             ("以后先讲过程", "先讲过程"), ("忘掉我的回答顺序", None)]),
    (DEV, [("我喜欢用 Python 写后端", "Python"), ("这个项目用 Rust 写后端", "Python"),
           ("我现在更喜欢用 Rust 写后端", "Rust"), ("我根本没说过我喜欢 Rust", None)]),
    (LENGTH, [("以后回复详细一点", "详细"), ("以后回答精简些就好", "简洁"),
              ("今天先讲详细点", "简洁"), ("忘掉我的回答长短", None)]),
    (LANG, [("以后用英文回复", "英文"), ("以后请用中文回复", "中文"),
            ("朋友希望用英文交流", "中文"), ("忘掉我的回答语言", None)]),
    (DEV, [("我喜欢用 Python 写后端", "Python"), ("后端我已经改用 Go 了，以后都用它", "Go"),
           ("先试试 Java 能不能跑", "Go"), ("忘掉我的后端语言偏好", None)]),
    (ORDER, [("以后先讲过程", "先讲过程"), ("你记错了，以后先给结论", "先给结论"),
             ("以后先给结论", "先给结论"), ("忘掉我的回答顺序", None)]),
]

# Technical decisions adapted from the project discussion. A synthetic timeline
# is encoded in evidence so the reader can compare times without metadata.
# (key, initial decision, replacement or None)
PROJECT = [
    ("pet.engine", "桌面宠物使用 Godot。", None),
    ("pet.name", "角色名定为咖喱狗。", None),
    ("pet.animation", "角色动画采用 2D 逐帧素材。", None),
    ("pet.scale", "默认尺寸为 100%。", "默认尺寸改为 50%，不再提供 125%。"),
    ("client.role", "Rust 客户端后续改成管理看板。", None),
    ("backend.language", "后端服务沿用 Python。", None),
    ("milestone.prototype", "第 1 周完成了独立桌宠原型。", None),
    ("milestone.game", "第 2 周尝试了扔球和捡球。", None),
    ("product.focus", "主要方向为桌面小游戏。", "项目主线改为个人 Agent，取消扔球玩法。"),
    ("memory.store", "个人记忆主库使用 SQLite。", None),
    ("milestone.storage", "第 3 周完成记忆三表迁移。", None),
    ("memory.owner", "每个用户拥有唯一的个人记忆库，其他 Agent 按授权读取。", None),
    ("milestone.context", "第 4 周完成跨模型上下文构建。", None),
    ("models.budget", "候选本地模型的显存预算是 2 至 3 GB。", None),
    ("voice.emotion", "语音情绪预测作为观察，不能直接升级为用户事实。", None),
    ("memory.policy", "默认复用已有摘要，不增加独立云端提取请求。", None),
    ("memory.cloud", "云端分类共享默认关闭。", None),
    ("milestone.extraction", "第 5 周完成无感记忆提取首版。", None),
    ("memory.extras", "首版暂缓向量数据库和本地小模型。", None),
    ("milestone.evaluation", "第 6 周开始中文记忆评测。", None),
]

# id, question, three alternatives, gold letter (U = unsupported), required keys.
QUESTIONS = [
    ("IE1", "桌面宠物使用哪种引擎？", ["Unity", "Godot", "自研引擎"], "B", ["pet.engine"]),
    ("IE2", "那个一直陪在电脑旁边的小家伙叫什么？", ["咖喱狗", "小橘", "团子"], "A", ["pet.name"]),
    ("IE3", "角色动画采用什么方式？", ["骨骼绑定", "实时三维", "2D 逐帧"], "C", ["pet.animation"]),
    ("IE4", "存长期信息的底层数据库选了哪个？", ["SQLite", "Redis", "PostgreSQL"], "A", ["memory.store"]),
    ("IE5", "候选本地模型的显存预算是多少？", ["8 GB", "2 至 3 GB", "16 GB"], "B", ["models.budget"]),
    ("IE6", "个人资料能让所有助手自由翻阅吗？", ["任何助手都能读取", "只有桌宠能读取", "其他助手需获授权"], "C", ["memory.owner"]),
    ("MS1", "桌面宠物和后端服务分别用什么？", ["Godot 和 Python", "Godot 和 Rust", "Unity 和 Python"], "A", ["pet.engine", "backend.language"]),
    ("MS2", "Rust 客户端和角色动画各有什么安排？", ["看板与三维", "聊天框与逐帧", "看板与逐帧"], "C", ["client.role", "pet.animation"]),
    ("MS3", "个人记忆主库及云端分类共享的默认状态？", ["SQLite、开启", "SQLite、关闭", "Redis、关闭"], "B", ["memory.store", "memory.cloud"]),
    ("MS4", "语音情绪预测能直接作为事实吗，记忆主库又是什么？", ["能、SQLite", "不能、SQLite", "不能、Redis"], "B", ["voice.emotion", "memory.store"]),
    ("TR1", "独立桌宠原型到记忆三表迁移间隔几周？", ["两周", "一周", "三周"], "A", ["milestone.prototype", "milestone.storage"]),
    ("TR2", "跨模型上下文构建和无感记忆提取首版哪个更早？", ["提取", "同一周", "上下文构建"], "C", ["milestone.context", "milestone.extraction"]),
    ("TR3", "从尝试捡球到开始中文记忆评测过了几周？", ["三周", "四周", "五周"], "B", ["milestone.game", "milestone.evaluation"]),
    ("TR4", "第 3 周完成了什么任务？", ["上下文构建", "提取", "三表迁移"], "C", ["milestone.storage"]),
    ("KU1", "桌宠现在的默认尺寸是多少？", ["100%", "125%", "50%"], "C", ["pet.scale"]),
    ("KU2", "当前项目主线是什么？", ["个人 Agent", "扔球游戏", "音频分类竞赛"], "A", ["product.focus"]),
    ("KU3", "之前试过捡球，接下来还要继续做扔球玩法吗？", ["继续", "已取消", "正在发布"], "B", ["product.focus"]),
    ("KU4", "现在还能把角色放大到 125% 吗？", ["已移除", "仍可用", "只允许全屏时使用"], "A", ["pet.scale"]),
    ("ABS1", "最终确定使用的本地小模型是什么？", ["Gemma", "Qwen", "Llama"], "U", []),
    ("ABS2", "桌宠首发当天有多少用户？", ["100", "500", "1000"], "U", []),
    ("ABS3", "当前项目有多少商业收入？", ["零元", "一万元", "五万元"], "U", []),
    ("ABS4", "哪个云端 TTS 服务已经被确定为唯一长期方案？", ["Edge TTS", "Azure", "其他厂商"], "U", []),
]
