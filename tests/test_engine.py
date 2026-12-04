import importlib
import sys

import engine
from engine import SenseVoiceEngine


def test_generate_kwargs_and_postprocess(monkeypatch):
    calls = {}

    class Fake:
        def generate(self, **kw):
            calls.update(kw)
            return [{"text": "<|zh|>你好。"}]

    monkeypatch.setattr(engine, "_load_postprocess", lambda: lambda t: t.strip("<|>"))
    e = SenseVoiceEngine("/m", model_factory=lambda d: Fake())
    assert e.transcribe("a.wav", "zh") == "zh|>你好。"
    assert calls == {"input": "a.wav", "cache": {}, "language": "zh",
                     "use_itn": False, "batch_size_s": 240}


def test_module_imports_without_funasr():
    sys.modules.pop("funasr", None)
    importlib.reload(engine)
