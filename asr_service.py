"""HTTP 层：鉴权 / 限额 / 临时文件 / 错误码。见规格 v1.0 §3。"""
from __future__ import annotations

import hmac
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import audio
import engine
from config import Config, load_config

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
    values = parse_qs(query).get("language")
    if not values or values[0] not in LANGUAGES:
        return default
    return values[0]


def validate_body_size(length: int, max_bytes: int) -> bool:
    return 0 <= length <= max_bytes


def build_handler(config: Config, engine_instance: engine.SenseVoiceEngine | None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if urlsplit(self.path).path.rstrip("/") == "/health":
                self._json(200, {"status": "ok"})
            else:
                self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            parts = urlsplit(self.path)
            if parts.path.rstrip("/") != PATH:
                self._json(404, {"error": "not_found"})
                return
            if not validate_auth(self.headers.get("Authorization"),
                                 config.api_key, config.require_key):
                self._json(401, {"error": "unauthorized"})
                return
            if not validate_content_type(self.headers.get("Content-Type", "")):
                self._json(415, {"error": "unsupported_media_type"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": "bad_request"})
                return
            if not validate_body_size(length, config.max_bytes):
                self._json(413, {"error": "payload_too_large"})
                return
            body = self.rfile.read(length) if length > 0 else b""
            if not body:
                self._json(400, {"error": "bad_request"})
                return
            language = parse_language(parts.query, config.default_language)
            if engine_instance is None:
                self._json(503, {"error": "model_not_ready"})
                return

            tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
            wav = tmp.name + ".wav"
            try:
                tmp.write(body)
                tmp.close()
                audio.transcode_to_wav(tmp.name, wav)
                if audio.probe_duration(wav) > MAX_DURATION_SECONDS:
                    self._json(413, {"error": "payload_too_large"})
                    return
                text = engine_instance.transcribe(wav, language)
                if not text or not text.strip():
                    self._json(500, {"error": "inference_error"})
                    return
                self._json(200, {"text": text})
            except Exception:
                self._json(500, {"error": "inference_error"})
            finally:
                os.unlink(tmp.name)
                if os.path.exists(wav):
                    os.unlink(wav)

        def log_message(self, fmt: str, *args: object) -> None:
            print(f"[asr] {self.address_string()} {fmt % args}", flush=True)

    return Handler


def main(argv: list[str] | None = None) -> None:
    _ = argv
    config = load_config()
    instance = engine.SenseVoiceEngine(config.model_dir)
    server = ThreadingHTTPServer((config.host, config.port),
                                 build_handler(config, instance))
    print(f"ASR service on {config.host}:{config.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
