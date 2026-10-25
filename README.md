# Emo Agent · 心伴

> 「心伴」——中文语音情绪陪伴应用：本地分析你的语音情绪，带记忆地陪你聊天，可作为网页或原生桌面应用运行。

一句话技术栈：React + FastAPI + PyTorch 本地多模态情绪分析，DeepSeek 驱动的陪伴对话，Rust/Tauri 桌面壳——纯本地优先的开源情绪陪伴智能体。

情绪分析仅作参考，不构成心理或医疗诊断。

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
cd frontend
npm ci
npm run dev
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

## 开发

```powershell
pytest
```

第三方数据集和模型的来源与权利说明见 [`DATASET_NOTICE.md`](DATASET_NOTICE.md)。
