from types import SimpleNamespace

import audio
from audio import AudioError, build_ffmpeg_command, parse_duration, transcode_to_wav


def test_ffmpeg_command():
    assert build_ffmpeg_command("a.webm", "b.wav") == [
        "ffmpeg", "-y", "-loglevel", "error", "-i", "a.webm",
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "b.wav"]


def test_parse_duration():
    assert parse_duration("5.25\n") == 5.25
    try:
        parse_duration("nope")
    except AudioError:
        return
    raise AssertionError("must reject garbage")


def test_transcode_raises_on_nonzero_exit(monkeypatch):
    monkeypatch.setattr(audio.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=1, stderr=b"bad"))
    try:
        transcode_to_wav("a", "b")
    except AudioError:
        return
    raise AssertionError("must fail")
