import io
import json
import os
import wave
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from threading import Thread

import asr_service
from asr_service import (build_handler, parse_language, validate_auth,
                         validate_body_size, validate_content_type)
from config import load_config


class FakeEngine:
    def __init__(self, text="你好"):
        self.text = text

    def transcribe(self, path, language="zh"):
        return self.text


def _call(handler, body=b"audio", ctype="audio/wav", auth="Bearer k"):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    Thread(target=srv.serve_forever, daemon=True).start()
    try:
        conn = HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        conn.request("POST", "/v1/audio/transcriptions?language=zh", body=body,
                     headers={"Authorization": auth, "Content-Type": ctype})
        r = conn.getresponse()
        return r.status, json.loads(r.read())
    finally:
        srv.shutdown()


def test_validate_auth():
    assert validate_auth("Bearer k", "k", True) is True
    assert validate_auth("Bearer x", "k", True) is False
    assert validate_auth(None, "", False) is True


def test_parse_language_unknown_falls_back():
    assert parse_language("language=xx", "zh") == "zh"
    assert parse_language("language=en", "zh") == "en"


def test_multipart_rejected():
    assert validate_content_type("multipart/form-data; boundary=x") is False
    assert validate_content_type("audio/webm;codecs=opus") is True


def test_body_size_limit():
    assert validate_body_size(12582912, 12582912) is True
    assert validate_body_size(12582913, 12582912) is False


def test_empty_text_is_error():
    cfg = load_config({"ASR_API_KEY": "k", "ASR_MODEL_DIR": "/m"})
    status, body = _call(build_handler(cfg, FakeEngine(text="   ")))
    assert status == 500 and body == {"error": "inference_error"}


def test_model_not_ready():
    cfg = load_config({"ASR_API_KEY": "k", "ASR_MODEL_DIR": "/m"})
    status, body = _call(build_handler(cfg, None))
    assert status == 503 and body == {"error": "model_not_ready"}


def test_temp_file_removed_on_failure(monkeypatch):
    cfg = load_config({"ASR_API_KEY": "k", "ASR_MODEL_DIR": "/m"})
    paths = []

    def boom(src, dst):
        paths.append(src)
        raise RuntimeError("boom")

    monkeypatch.setattr(asr_service.audio, "transcode_to_wav", boom)
    status, _ = _call(build_handler(cfg, FakeEngine()))
    assert status == 500
    assert len(paths) == 1 and not os.path.exists(paths[0])


def _wav_bytes():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def test_end_to_end_ok():
    cfg = load_config({"ASR_API_KEY": "k", "ASR_MODEL_DIR": "/m"})
    status, body = _call(build_handler(cfg, FakeEngine()), body=_wav_bytes())
    assert status == 200 and body == {"text": "你好"}
