# Emo Agent Frontend

Product frontend built with Vite, React, TypeScript/TSX, Tailwind CSS and Radix-style components. The visual direction is based on the Figma Make export, while all displayed analysis data comes from the real FastAPI backend.

The conversation input keeps two first-class audio entry points:

- microphone recording;
- upload an existing `.wav`, `.mp3`, `.m4a`, `.flac`, or `.webm` file.

Both call `POST /api/analyze-audio`. Uploads try multipart first and fall back to a raw request body with `Content-Type` and `X-Filename` when needed.

Text messages call `POST /api/agent/chat/stream` and consume SSE events for incremental replies. If streaming is unavailable, the frontend falls back to `POST /api/agent/chat`. The backend uses the DeepSeek tool-calling loop when configured and a local safe response when no API key is available.

Voice replies are enabled by default and can be toggled in the header. Text uses SSE; `speech.ts` buffers complete sentences (or up to 80 characters), calls `POST /api/tts`, prefetches one next sentence, and plays MP3s in text order. The endpoint accepts `{ "text": "…" }` (1–12,000 characters), using Edge TTS's Chinese female voice `zh-CN-XiaoxiaoNeural`. The send button stops the current request and speech queue. Switching sessions stops speech while the original chat continues; starting microphone recording stops the current reply. Completed replies also retain manual playback. This online feature sends reply text to Microsoft's speech service and needs `edge-tts` in the backend environment, without a speech API key.

Audio recording/upload requests use `Accept: text/event-stream` on `/api/analyze-audio`. The backend sends an `analysis` event after local inference, followed by the same `session`, tool, text, `final`, and `done` events used by text chat. Existing clients without this header receive the original JSON response. A partial stream failure preserves visible text and never automatically replays the request; JSON fallback is limited to an unsupported stream endpoint (HTTP 404/405). Network failures do not trigger an automatic retry, since the server may already have started work. Native web-search replies retain complete-result validation before their text is released. Conversation messages, analysis and tools remain in backend SQLite; generated playback audio is temporary browser memory.

## Install

```powershell
npm install --cache .npm-cache
```

Dependencies are recorded in `package.json` and locked in `package-lock.json`.

## Development

Start the backend first:

```powershell
D:\Anaconda\envs\emotion-agent\python.exe -m backend.run_fastapi --host 127.0.0.1 --port 7860
```

Then start Vite:

```powershell
npm run dev
```

Vite proxies `/api/*` to `http://127.0.0.1:7860`.

## Build for FastAPI Hosting

```powershell
npm run build
```

The build output is written to `frontend/dist/`. FastAPI serves that directory at `/` when it exists.


## Workspace 开发

依赖在仓库根目录执行 `npm ci` 安装。使用根目录 `npm run build:local` 构建，输出继续是 `frontend/dist`。公共应用位于 `packages/app`，公共 API 与类型位于 `packages/api-client`；原 `src` 文件仅为兼容转导出。修改公共实现应在包内进行。Tauri 窗口与设置通过 `src/desktop.ts` 注入。
