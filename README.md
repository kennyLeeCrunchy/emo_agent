# Emo Agent · 心伴

[Godot 桌宠](pet/README.md) 是独立的 Windows 交互原型，支持动作、拖动、鼠标跟随与托盘。角色素材需自行准备，尚未接入 Agent 后端。

> 「心伴」——中文语音情绪陪伴应用：本地分析你的语音情绪，带记忆地陪你聊天，可作为网页或原生桌面应用运行。

一句话技术栈：React + FastAPI + PyTorch 本地多模态情绪分析，DeepSeek 驱动的陪伴对话，Rust/Tauri 桌面壳——纯本地优先的开源情绪陪伴智能体。

情绪分析仅作参考，不构成心理或医疗诊断。

## 个人记忆与登录

本机用下面的 Python 命令启动服务，打开终端显示的 **Private local access** 链接。开发时若使用 Vite，把该链接的端口换成 Vite 实际端口，保留井号后的临时凭证。重启后端后请重新打开新链接。链接等同本人访问权限，请勿共享或记录到公共日志。也可以事先设置随机的 `EMO_AGENT_LOCAL_TOKEN`（至少 32 位 URL 安全字符），自行使用 `/#emo-token=凭证`。不要将本地服务绑定到公网。

桌面版需要重新构建 Tauri 和前端，两者自动完成本机凭证交接。桌面默认数据目录为 `%LOCALAPPDATA%/EmoAgent/data`，源码开发默认仍用 `backend/data/emo_agent_memory.sqlite3`。指定 `EMO_AGENT_MEMORY_DB` 可让开发端指向同一档案。旧库有数据时先阅读[身份绑定与离线迁移](architecture/P3.2-统一用户身份与记忆CRUD.md)，不要直接覆盖。

进入情绪页的「个人记忆」，按全局或项目 ID 管理记录。展开「自动积累」后可以选择从新对话中保存低风险偏好。试着说「以后先给结论」，再查看记录的来源、版本或撤销它。开启前的聊天不会被批量导入。

自动积累与云端分类共享默认关闭。回答风格、开发偏好可分别授权。首次保存设置后，分类选择取代旧版 `EMO_AGENT_CLOUD_PREFERENCES` 开关。DeepSeek 当前对话、会话摘要和在线朗读仍会发送各自需要的文字。详见 [P3.4 设计与验证](architecture/P3.4-无感记忆提取与冲突更新.md)。

### 中文个人记忆评测

[P3.5 评测报告](architecture/P3.5-中文个人记忆评测.md) 分别记录短对话提取、摘要后入库、跨会话更新、项目检索、真实回答与授权路由。运行 `python -m benchmarks.p35 --replay benchmarks/p35/baseline.json` 即可用已保存的候选离线复测当前代码。运行 `python -m benchmarks.p35.chat` 检查普通聊天与搜索路径。两项均使用隔离的内存数据库。

[P3.6.1 路由复测](architecture/P3.6.1-个人记忆与搜索路由.md) · [P3.6.2 记忆候选校验](architecture/P3.6.2-记忆候选证据校验.md) · 用 `python -m benchmarks.p35.grounding` 离线检查同义表达与错误候选。

[P3.6.3 口语化偏好更新与冲突处理](architecture/P3.6.3-口语化偏好更新与冲突处理.md) · 用 `python -m benchmarks.p35.updates` 回放跨会话替换、追加、纠错和临时例外。

## 本地运行

需要 Python 3.10+ 和 Node.js。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python -m backend.run_fastapi --host 127.0.0.1 --port 7860
```

也可以用 [uv](https://docs.astral.sh/uv/)（更快的 pip 替代，`winget install astral-sh.uv` 安装）：

```powershell
uv venv
.venv\Scripts\Activate.ps1
uv pip install -r backend/requirements.txt
python -m backend.run_fastapi --host 127.0.0.1 --port 7860
```

前端另开一个终端：

```powershell
npm ci
npm run dev --workspace=emo-agent-frontend
```

## 桌面客户端（Tauri）

`client/` 是可选的本地桌面壳：自动拉起 Python 后端（随机选用 7861-7869 端口）并在无边框原生窗口中加载应用，关闭窗口时自动清理后端进程。需要 Rust（MSVC 工具链）。

```powershell
cd client\src-tauri
cargo run            # 开发运行
cargo build --release   # 产出 target\release\emo-agent-client.exe
```

Python 解释器按顺序解析：`EMO_CLIENT_PYTHON` 环境变量 → 仓库 `.venv` → conda `emotion-agent` 环境。DeepSeek Key 可在客户端右上角设置面板中配置（存于 `%LOCALAPPDATA%\EmoAgent\settings.json`，优先于环境变量），或直接沿用 `DEEPSEEK_API_KEY` 环境变量。

完整语音分析需要自行配置本地推理权重。DeepSeek 对话功能可通过环境变量配置 `DEEPSEEK_API_KEY`；不要把密钥提交到仓库。

客户端默认开启“语音回复”：DeepSeek 文字通过 SSE 逐段显示，回复按短句送入 [Edge TTS](https://github.com/rany2/edge-tts)，使用中文女声“晓晓”（`zh-CN-XiaoxiaoNeural`）顺序播报，并提前准备下一句。录音和上传音频完成本地分析后也走流式回复。右上角可关闭自动朗读；发送按钮在生成期间可停止文字与声音，单条回复也保留“朗读 / 停止”。切换或新建会话只停止声音，原回复继续在后台完成；开始录音则停止当前回复与声音。语音合成需要联网，会把回复文字发送给微软语音服务，无需配置语音 API Key。已有环境需重新安装 `backend/requirements.txt`，再重启客户端。

Conda Python 3.10 环境若在导入语音服务时出现 `[ASN1: NOT_ENOUGH_DATA]`，可运行 `conda install -n emotion-agent openssl=3.5.9` 修复旧版 OpenSSL 的证书解析兼容问题。

## 开发

多端共享代码、接口契约与发布流程见 [多端统一地基设计](architecture/多端统一地基.md)。

```powershell
python tools/export-contracts.py --check
npm run check:boundaries
npm run test:client
pytest
npm run build:local
npm run build:sites
npm run build:packages
```

在仓库根目录执行 `npm ci`，开发只维护根 `package-lock.json`，两端原锁文件暂留作迁移参考。`packages/app` 保存共享界面和语音队列，`packages/api-client` 保存 HTTP/SSE 与契约类型；`frontend/` 和 Sites 是宿主入口。桌面继续加载 `frontend/dist`，原生能力由 `frontend/src/desktop.ts` 注入。

`npm run release:sites` 生成 `.release/sites-<时间>/`：包含编译后的共享包、独立依赖锁与版本摘要，不依赖父仓库源码。发布前在该目录运行 `npm ci` 和 Sites 正式构建助手；保留站点身份与受众。该命令只准备本地产物。子仓库改动应先提交，再更新父仓库 gitlink；首次检出需具备 Sites 子仓库读取权限。

契约模型位于 `backend/contracts.py`；修改后运行 `python tools/export-contracts.py`，将生成的 Schema 与 TS 类型一起纳入审查。音频分析内部字段与记忆领域类型仍由共享包集中维护，逐步补充完整 Pydantic 模型。

## 许可与素材声明

- 原创源代码按 [`LICENSE`](LICENSE) 中的 MIT 协议开源。
- 项目中涉及的所有非原创美术形象、角色设计、图标及桌宠视觉素材均非作者原创，版权归原作者及相关权利人所有，**仅供个人学习与非商业用途，禁止商用**，不包含在代码开源许可范围内。
- 第三方数据集和模型的来源与权利说明见 [`DATASET_NOTICE.md`](DATASET_NOTICE.md)。
