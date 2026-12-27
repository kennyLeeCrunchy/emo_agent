"""Run the FastAPI local backend with uvicorn."""

from __future__ import annotations

import argparse
import os
import secrets
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FastAPI Emo Agent backend.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind.")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn reload.")
    parser.add_argument("--ssl-certfile", default=None, help="Path to HTTPS certificate file.")
    parser.add_argument("--ssl-keyfile", default=None, help="Path to HTTPS private key file.")
    return parser.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    if os.getenv("EMO_AGENT_PUBLIC_MODE","").lower() not in ("true","1","yes","on"):
        if "EMO_AGENT_LOCAL_TOKEN" not in os.environ:
            token = secrets.token_urlsafe(32)
            os.environ["EMO_AGENT_LOCAL_TOKEN"] = token
            scheme = "https" if args.ssl_certfile else "http"
            print(f"Private local access: {scheme}://127.0.0.1:{args.port}/#emo-token={token}", flush=True)
    uvicorn.run(
        "backend.fastapi_app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )


if __name__ == "__main__":
    main()
