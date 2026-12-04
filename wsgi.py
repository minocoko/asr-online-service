"""WSGI entry point for gunicorn."""
import os
import sys

# Ensure we can import local modules
sys.path.insert(0, os.path.dirname(__file__))

from asr_service import build_handler, main
from config import load_config
from engine import SenseVoiceEngine

# Global engine instance (loaded once per worker process)
_engine_instance = None
_config = None

def get_engine():
    global _engine_instance, _config
    if _engine_instance is None:
        _config = load_config()
        _engine_instance = SenseVoiceEngine(_config.model_dir)
    return _engine_instance

def get_config():
    global _config
    if _config is None:
        _config = load_config()
    return _config

# Build the handler once per worker
_handler = None

def get_handler():
    global _handler
    if _handler is None:
        _handler = build_handler(get_config(), get_engine())
    return _handler

# WSGI application
def application(environ, start_response):
    """WSGI application entry point."""
    handler_class = get_handler()
    
    # Create a mock request handler for this request
    from http.server import BaseHTTPRequestHandler
    from io import BytesIO
    from urllib.parse import urlsplit, parse_qs
    import json
    
    class WSGIRequestHandler(BaseHTTPRequestHandler):
        def __init__(self, environ, start_response):
            self.environ = environ
            self.start_response = start_response
            self.request_body = b""
            self.response_status = 200
            self.response_headers = {}
            self.response_body = b""
            
            # Parse request
            self.path = environ.get('PATH_INFO', '/')
            self.command = environ.get('REQUEST_METHOD', 'GET')
            self.headers = self._parse_headers(environ)
            self.client_address = (environ.get('REMOTE_ADDR', '127.0.0.1'), 0)
            self.server = None
            
            # Read request body
            content_length = int(environ.get('CONTENT_LENGTH', 0) or 0)
            if content_length > 0:
                self.request_body = environ['wsgi.input'].read(content_length)
            
            # Process request
            self._process_request()
        
        def _parse_headers(self, environ):
            headers = {}
            for key, value in environ.items():
                if key.startswith('HTTP_'):
                    header_name = key[5:].replace('_', '-').title()
                    headers[header_name] = value
                elif key in ('CONTENT_TYPE', 'CONTENT_LENGTH'):
                    headers[key.replace('_', '-').title()] = value
            return headers
        
        def _process_request(self):
            try:
                # Route
                if self.path == '/health' and self.command == 'GET':
                    self._send_json(200, {"status": "ok"})
                    return
                
                if self.path == '/v1/audio/transcriptions' and self.command == 'POST':
                    self._handle_transcribe()
                    return
                
                self._send_json(404, {"error": "not_found"})
            except Exception as e:
                self._send_json(500, {"error": "inference_error"})
        
        def _handle_transcribe(self):
            from asr_service import (
                validate_auth, validate_content_type, parse_language,
                validate_body_size, PATH, LANGUAGES, MAX_DURATION_SECONDS
            )
            from config import load_config
            from engine import SenseVoiceEngine
            import audio
            import tempfile
            import os
            
            config = get_config()
            engine_instance = get_engine()
            
            # Auth
            auth_header = self.headers.get('Authorization')
            if not validate_auth(auth_header, config.api_key, config.require_key):
                self._send_json(401, {"error": "unauthorized"})
                return
            
            # Content-Type
            ctype = self.headers.get('Content-Type', '')
            base = ctype.split(";", 1)[0].strip().lower()
            if not (base.startswith("audio/") or base == "application/octet-stream"):
                self._send_json(415, {"error": "unsupported_media_type"})
                return
            
            # Body size
            length = len(self.request_body)
            if not (0 <= length <= config.max_bytes):
                self._send_json(413, {"error": "payload_too_large"})
                return
            
            if not self.request_body:
                self._send_json(400, {"error": "bad_request"})
                return
            
            # Language
            query = self.environ.get('QUERY_STRING', '')
            from urllib.parse import parse_qs
            values = parse_qs(query).get("language")
            if not values or values[0] not in {"zh", "auto", "en", "ja", "ko", "yue"}:
                language = config.default_language
            else:
                language = values[0]
            
            # Save to temp file and transcribe
            tmp = tempfile.NamedTemporaryFile(suffix=".bin", delete=False)
            wav = tmp.name + ".wav"
            try:
                tmp.write(self.request_body)
                tmp.close()
                
                # Import here to avoid circular imports
                import audio
                import os
                
                audio.transcode_to_wav(tmp.name, wav)
                
                if audio.probe_duration(wav) > 600:
                    self._send_json(413, {"error": "payload_too_large"})
                    return
                
                text = engine_instance.transcribe(wav, language)
                if not text or not text.strip():
                    self._send_json(500, {"error": "inference_error"})
                    return
                
                self._send_json(200, {"text": text})
            except Exception:
                self._send_json(500, {"error": "inference_error"})
            finally:
                try:
                    os.unlink(tmp.name)
                except:
                    pass
                if os.path.exists(wav):
                    try:
                        os.unlink(wav)
                    except:
                        pass
        
        def _send_json(self, status, payload):
            import json
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.start_response(f"{status} OK", [
                ("Content-Type", "application/json; charset=utf-8"),
                ("Content-Length", str(len(body)))
            ])
            self.response_body = body
    
    # Create handler instance
    handler = WSGIRequestHandler(environ, start_response)
    return [handler.response_body]

# For gunicorn --check-config
if __name__ == "__main__":
    from gunicorn.app.wsgiapp import run
    run()
