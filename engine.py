"""FunASR SenseVoiceSmall 推理：单例 + 串行锁 + 后处理口径对齐。"""
from __future__ import annotations

import threading
from typing import Any, Callable


def _load_postprocess() -> Callable[[str], str]:
    from funasr.utils.postprocess_utils import rich_transcription_postprocess

    return rich_transcription_postprocess


def postprocess(text: str) -> str:
    return _load_postprocess()(text).strip()


def _default_factory(model_dir: str) -> Any:
    from funasr import AutoModel

    return AutoModel(model=model_dir, device="cpu", disable_update=True,
                     disable_pbar=True)


class SenseVoiceEngine:
    def __init__(self, model_dir: str,
                 model_factory: Callable[[str], Any] | None = None) -> None:
        self._model = (model_factory or _default_factory)(model_dir)
        self._lock = threading.Lock()

    def transcribe(self, audio_path: str, language: str = "zh") -> str:
        with self._lock:
            out = self._model.generate(input=audio_path, cache={}, language=language,
                                       use_itn=False, batch_size_s=240)
        raw = out[0]["text"] if out else ""
        text = postprocess(raw) if raw else ""
        if not text:
            raise ValueError("empty transcription")
        return text
