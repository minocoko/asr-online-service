"""服务配置：全部来自环境变量，默认值与规格 v1.0 §3.2 一致。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Config:
    host: str
    port: int
    api_key: str
    require_key: bool
    model_dir: str
    max_bytes: int
    default_language: str


def load_config(environ: Mapping[str, str] | None = None) -> Config:
    env = os.environ if environ is None else environ
    require_key = env.get("ASR_REQUIRE_KEY", "1").strip().lower() in ("1", "true", "yes")
    api_key = env.get("ASR_API_KEY", "").strip()
    model_dir = env.get("ASR_MODEL_DIR", "").strip()
    if require_key and not api_key:
        raise SystemExit("ASR_API_KEY must be set when ASR_REQUIRE_KEY is enabled")
    if not model_dir:
        raise SystemExit("ASR_MODEL_DIR must be set")
    return Config(
        host=env.get("ASR_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=int(env.get("ASR_PORT", "8765")),
        api_key=api_key,
        require_key=require_key,
        model_dir=model_dir,
        max_bytes=int(env.get("ASR_MAX_BYTES", "12582912")),
        default_language=env.get("ASR_DEFAULT_LANGUAGE", "zh").strip() or "zh",
    )
