"""音频预处理：ffmpeg 转 16 kHz 单声道 wav，ffprobe 读时长。"""
from __future__ import annotations

import subprocess


class AudioError(RuntimeError):
    """转码或探测失败。消息只含 stderr 摘要，不回显请求体。"""


def build_ffmpeg_command(src: str, dst: str) -> list[str]:
    return ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst]


def build_ffprobe_command(path: str) -> list[str]:
    return ["ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", path]


def parse_duration(stdout: str) -> float:
    try:
        return float(stdout.strip())
    except (ValueError, AttributeError):
        raise AudioError(f"cannot parse duration: {stdout[:80]!r}") from None


def transcode_to_wav(src: str, dst: str) -> None:
    result = subprocess.run(build_ffmpeg_command(src, dst), check=False,
                            capture_output=True)
    if result.returncode != 0:
        detail = (result.stderr or b"").decode("utf-8", "replace")[:200]
        raise AudioError(f"ffmpeg failed: {detail}")


def probe_duration(path: str) -> float:
    result = subprocess.run(build_ffprobe_command(path), check=False,
                            capture_output=True)
    if result.returncode != 0:
        detail = (result.stderr or b"").decode("utf-8", "replace")[:200]
        raise AudioError(f"ffprobe failed: {detail}")
    return parse_duration(result.stdout.decode("utf-8", "replace"))
