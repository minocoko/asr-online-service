"""FastAPI 应用契约测试：不加载真模型，用假引擎验证 HTTP 契约与规格 v1.0 §3 一致。"""
import io
import wave

import pytest
from fastapi.testclient import TestClient

import app as app_module
from app import create_app


class FakeEngine:
    def __init__(self, text="你好"):
        self.text = text

    def transcribe(self, path, language="zh"):
        return self.text


def _wav_bytes(seconds=0.5, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    # 假配置 + 假引擎，跳过真实模型加载
    monkeypatch.setenv("ASR_API_KEY", "k")
    monkeypatch.setenv("ASR_MODEL_DIR", "/nonexistent")
    monkeypatch.setenv("ASR_REQUIRE_KEY", "1")
    fake = FakeEngine()

    def fake_load(environ=None):
        from config import Config
        return Config(host="127.0.0.1", port=8765, api_key="k", require_key=True,
                      model_dir="/nonexistent", max_bytes=12582912, default_language="zh")

    monkeypatch.setattr(app_module, "load_config", fake_load)
    monkeypatch.setattr(app_module.engine, "SenseVoiceEngine", lambda d: fake)
    # 转码/探测用假实现，避免依赖 ffmpeg
    monkeypatch.setattr(app_module.audio, "transcode_to_wav", lambda s, d: None)
    monkeypatch.setattr(app_module.audio, "probe_duration", lambda p: 0.5)

    with TestClient(create_app()) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_transcribe_success(client):
    r = client.post("/v1/audio/transcriptions?language=zh",
                    content=_wav_bytes(),
                    headers={"Authorization": "Bearer k", "Content-Type": "audio/wav"})
    assert r.status_code == 200
    assert r.json() == {"text": "你好"}


def test_unauthorized(client):
    r = client.post("/v1/audio/transcriptions", content=_wav_bytes(),
                    headers={"Content-Type": "audio/wav"})
    assert r.status_code == 401
    assert r.json() == {"error": "unauthorized"}


def test_wrong_key(client):
    r = client.post("/v1/audio/transcriptions", content=_wav_bytes(),
                    headers={"Authorization": "Bearer wrong", "Content-Type": "audio/wav"})
    assert r.status_code == 401


def test_bad_content_type(client):
    r = client.post("/v1/audio/transcriptions", content=b"x",
                    headers={"Authorization": "Bearer k", "Content-Type": "text/plain"})
    assert r.status_code == 415
    assert r.json() == {"error": "unsupported_media_type"}


def test_octet_stream_accepted(client):
    r = client.post("/v1/audio/transcriptions?language=zh", content=_wav_bytes(),
                    headers={"Authorization": "Bearer k",
                             "Content-Type": "application/octet-stream"})
    assert r.status_code == 200


def test_empty_body(client):
    r = client.post("/v1/audio/transcriptions", content=b"",
                    headers={"Authorization": "Bearer k", "Content-Type": "audio/wav"})
    assert r.status_code == 400
    assert r.json() == {"error": "bad_request"}


def test_payload_too_large(client, monkeypatch):
    # max_bytes 改小以触发 413
    def fake_load(environ=None):
        from config import Config
        return Config(host="127.0.0.1", port=8765, api_key="k", require_key=True,
                      model_dir="/nonexistent", max_bytes=10, default_language="zh")
    monkeypatch.setattr(app_module, "load_config", fake_load)
    with TestClient(create_app()) as c:
        r = c.post("/v1/audio/transcriptions", content=_wav_bytes(),
                   headers={"Authorization": "Bearer k", "Content-Type": "audio/wav"})
    assert r.status_code == 413
    assert r.json() == {"error": "payload_too_large"}


def test_inference_error_on_exception(client, monkeypatch):
    def boom(path, language="zh"):
        raise RuntimeError("model crashed")
    monkeypatch.setattr(app_module, "_transcribe_blocking",
                        lambda body, language, instance: boom(None, language))
    r = client.post("/v1/audio/transcriptions?language=zh", content=_wav_bytes(),
                    headers={"Authorization": "Bearer k", "Content-Type": "audio/wav"})
    assert r.status_code == 500
    assert r.json() == {"error": "inference_error"}


def test_404_unknown_path(client):
    r = client.get("/nope")
    assert r.status_code == 404


def test_too_long_maps_413(client, monkeypatch):
    monkeypatch.setattr(app_module.audio, "probe_duration", lambda p: 9999)
    r = client.post("/v1/audio/transcriptions?language=zh", content=_wav_bytes(),
                    headers={"Authorization": "Bearer k", "Content-Type": "audio/wav"})
    assert r.status_code == 413
    assert r.json() == {"error": "payload_too_large"}
