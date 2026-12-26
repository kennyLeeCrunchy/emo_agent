"""Local backend service helpers for the Module 7 web demo."""

from __future__ import annotations

import json
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from backend.agent_service import AgentInput, DeepSeekConfig, EmotionCompanionAgent, local_template_response
from backend.runtime_pipeline import LazyFullAudioAnalyzer


class PlaceholderAudioAnalyzer:
    """Replaceable analyzer until the full Whisper runtime pipeline is wired."""

    def analyze(self, audio_bytes: bytes, filename: str | None = None, content_type: str | None = None) -> dict[str, Any]:
        if not audio_bytes:
            raise ValueError("audio_bytes must not be empty.")
        return {
            "asr_text": "",
            "audio_prediction": None,
            "text_prediction": None,
            "fusion_prediction": "unknown",
            "audio_confidence": None,
            "text_confidence": None,
            "fusion_confidence": None,
            "emotion_curve": [],
            "keywords": [],
            "emotion_change_points": [],
            "possible_reasons": [
                {
                    "type": "backend_placeholder",
                    "text": "后端服务已接收音频，但真实 Whisper 分类和 ASR 推理管线尚未接入。",
                }
            ],
            "metadata": {
                "filename": filename,
                "content_type": content_type,
                "audio_bytes": len(audio_bytes),
            },
        }


def _parse_multipart_audio(raw: bytes, content_type: str) -> tuple[bytes, str | None, str | None]:
    """Extract the first form-data field named ``file`` without the removed cgi module."""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    message = BytesParser(policy=email_policy).parsebytes(header + raw)
    if not message.is_multipart():
        raise ValueError("request body is not valid multipart form data.")
    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        if part.get_param("name", header="content-disposition") != "file":
            continue
        payload = part.get_payload(decode=True)
        if not isinstance(payload, bytes):
            payload = b""
        return payload, part.get_filename(), part.get_content_type()
    raise ValueError("multipart form must include a file field named 'file'.")


def build_health_status(config: DeepSeekConfig | None = None) -> dict[str, Any]:
    config = config or DeepSeekConfig.from_env()
    return {
        "status": "ok",
        "service": "emo-agent-local-backend",
        "deepseek": {
            "configured": config.configured,
            "base_url": config.base_url,
            "model": config.model,
        },
        "web_search": {
            "configured": config.configured and config.enable_web_search,
            "provider": "deepseek_native",
            "api": "responses",
        },
        "endpoints": [
            "/api/health",
            "/api/analyze-audio",
            "/api/agent/chat",
            "/api/agent/chat/stream",
        ],
    }


def analyze_audio_bytes(
    audio_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
    analyzer: Any | None = None,
) -> dict[str, Any]:
    analyzer = analyzer or PlaceholderAudioAnalyzer()
    analysis = analyzer.analyze(audio_bytes, filename=filename, content_type=content_type)
    # The legacy standalone page keeps a deterministic fallback. The production
    # FastAPI path replaces this with the unified AgentOrchestrator response.
    feedback = local_template_response(AgentInput.from_mapping(analysis), reason="standalone_local_fallback")
    return {
        "ok": True,
        "analysis": analysis,
        "agent_feedback": feedback,
    }


def create_handler(analyzer: Any | None = None, agent: EmotionCompanionAgent | None = None) -> type[BaseHTTPRequestHandler]:
    analyzer = analyzer or LazyFullAudioAnalyzer()
    agent = agent or EmotionCompanionAgent()

    class EmoAgentHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/index.html"):
                self._send(200, INDEX_HTML, content_type="text/html; charset=utf-8")
                return
            if self.path.startswith("/api/health"):
                self._send_json(200, build_health_status(agent.config))
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            if not self.path.startswith("/api/analyze-audio"):
                self._send_json(404, {"ok": False, "error": "not_found"})
                return
            try:
                audio_bytes, filename, content_type = self._read_audio_upload()
                result = analyze_audio_bytes(
                    audio_bytes,
                    filename=filename,
                    content_type=content_type,
                    analyzer=analyzer,
                )
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": type(exc).__name__, "message": str(exc)})

        def _read_audio_upload(self) -> tuple[bytes, str | None, str | None]:
            content_type = self.headers.get("Content-Type", "application/octet-stream")
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("Request body is empty.")
            raw = self.rfile.read(length)
            if content_type.startswith("multipart/form-data"):
                return _parse_multipart_audio(raw, content_type)
            return raw, self.headers.get("X-Filename"), content_type

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False), content_type="application/json; charset=utf-8")

        def _send(self, status: int, body: str, content_type: str) -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return EmoAgentHandler


def run_server(host: str = "127.0.0.1", port: int = 7860, analyzer: Any | None = None) -> None:
    server = ThreadingHTTPServer((host, port), create_handler(analyzer=analyzer))
    print(f"Emo Agent backend running at http://{host}:{port}")
    server.serve_forever()


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>中文语音情绪陪伴智能体</title>
  <style>
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; font-family: "Microsoft YaHei", "Noto Sans SC", system-ui, sans-serif; color: #26313c; background: linear-gradient(135deg, #f7fbff, #f3fbf6); }
    main { width: min(720px, calc(100% - 32px)); padding: 28px; border: 1px solid #dbe8ee; border-radius: 14px; background: rgba(255, 255, 255, .88); box-shadow: 0 20px 60px rgba(56, 75, 98, .14); }
    h1 { margin: 0 0 10px; font-size: clamp(28px, 5vw, 44px); line-height: 1.15; }
    p { margin: 0; color: #6f7e8a; line-height: 1.8; }
    code { padding: 2px 6px; border-radius: 6px; background: #eaf6ff; color: #1f6f8f; }
  </style>
</head>
<body>
  <main>
    <h1>中文语音情绪陪伴智能体</h1>
    <p>React 前端尚未构建。请在 <code>frontend</code> 目录运行 <code>npm install</code> 和 <code>npm run build</code>，然后重新启动 FastAPI 服务。</p>
  </main>
</body>
</html>
"""


if __name__ == "__main__":
    run_server()
