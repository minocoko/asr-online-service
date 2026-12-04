"""FastAPI HTTP 层：鉴权 / 限额 / 临时文件 / 错误码。契约与规格 v1.0 §3 一致。

替换原 `asr_service.py` 的 `ThreadingHTTPServer`：改用 FastAPI + uvicorn，
多进程由部署层 `--workers` 承担（进程级隔离绕开 GIL），引擎在 lifespan 里
每 worker 加载一次。转码 / 推理 / 后处理口径完全复用 audio.py 与 engine.py，
`rich_transcription_postprocess` + `use_itn=False` + `language='zh'` 不变。

阻塞段（ffmpeg 转码 + ffprobe + 推理）统一放进线程池执行，事件循环不被卡住；
引擎内部自带串行锁，同进程内推理仍串行，避免并发打爆 CPU。
"""
from __future__ import annotations

import hmac
import os
import tempfile
from contextlib import asynccontextmanager
from typing import AsyncIterator

import audio
import engine
from config import Config, load_config
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

PATH = "/v1/audio/transcriptions"
LANGUAGES = frozenset({"zh", "auto", "en", "ja", "ko", "yue"})
MAX_DURATION_SECONDS = 600


def validate_auth(header: str | None, expected_key: str, require_key: bool) -> bool:
    if not require_key and not expected_key:
        return True
    if not header or not header.startswith("Bearer "):
        return False
    return hmac.compare_digest(header[7:].strip(), expected_key)


def validate_content_type(ctype: str) -> bool:
    base = ctype.split(";", 1)[0].strip().lower()
    return base.startswith("audio/") or base == "application/octet-stream"


def parse_language(query: str, default: str) -> str:
    from urllib.parse import parse_qs

    values = parse_qs(query).get("language")
    if not values or values[0] not in LANGUAGES:
        return default
    return values[0]


def validate_body_size(length: int, max_bytes: int) -> bool:
    return 0 <= length <= max_bytes


def _transcribe_blocking(body: bytes, language: str,
                         instance: engine.SenseVoiceEngine) -> str:
    """阻塞的转码 + 推理段；抛 AudioError / ValueError / Exception 由调用方兜底。"""
    tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
    wav = tmp.name + ".wav"
    try:
        tmp.write(body)
        tmp.close()
        audio.transcode_to_wav(tmp.name, wav)
        if audio.probe_duration(wav) > MAX_DURATION_SECONDS:
            raise _TooLong()
        text = instance.transcribe(wav, language)
        if not text or not text.strip():
            raise ValueError("empty transcription")
        return text
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
        if os.path.exists(wav):
            try:
                os.unlink(wav)
            except OSError:
                pass


class _TooLong(Exception):
    """音频超过 MAX_DURATION_SECONDS，映射 413。"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """每 worker 进程启动时加载一次模型（lifespan 在事件循环内执行）。"""
    config = load_config()
    instance = engine.SenseVoiceEngine(config.model_dir)
    app.state.config = config
    app.state.engine = instance
    try:
        yield
    finally:
        app.state.engine = None


def create_app() -> FastAPI:
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @app.post(PATH)
    async def transcribe(request: Request) -> Response:
        config: Config = request.app.state.config
        instance: engine.SenseVoiceEngine | None = request.app.state.engine

        if not validate_auth(request.headers.get("authorization"),
                             config.api_key, config.require_key):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        if not validate_content_type(request.headers.get("content-type", "")):
            return JSONResponse({"error": "unsupported_media_type"}, status_code=415)

        length_header = request.headers.get("content-length")
        try:
            length = int(length_header) if length_header is not None else 0
        except ValueError:
            return JSONResponse({"error": "bad_request"}, status_code=400)
        if not validate_body_size(length, config.max_bytes):
            return JSONResponse({"error": "payload_too_large"}, status_code=413)

        body = await request.body()
        if not body:
            return JSONResponse({"error": "bad_request"}, status_code=400)

        language = parse_language(request.url.query, config.default_language)
        if instance is None:
            return JSONResponse({"error": "model_not_ready"}, status_code=503)

        try:
            text = await run_in_threadpool(_transcribe_blocking, body, language, instance)
            return JSONResponse({"text": text})
        except _TooLong:
            return JSONResponse({"error": "payload_too_large"}, status_code=413)
        except Exception:
            return JSONResponse({"error": "inference_error"}, status_code=500)

    return app


app = create_app()
