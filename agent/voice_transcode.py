import json
import math
import signal
import subprocess
import tempfile
from pathlib import Path

MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_DURATION_SECONDS = 300
PROBE_TIMEOUT_SECONDS = 2
ENCODER_TIMEOUT_SECONDS = 10
OGG_MAGIC = b"OggS"

FFMPEG_ARGS = [
    "-hide_banner",
    "-nostdin",
    "-loglevel",
    "error",
    "-y",
]


class VoiceTranscodeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def looks_like_ogg(raw: bytes) -> bool:
    return len(raw) >= 4 and raw[:4] == OGG_MAGIC


def _probe_audio(path: str) -> tuple[float | None, bool]:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration,format_name:stream=codec_type,codec_name",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
            check=True,
        )
        probe = json.loads(result.stdout)
    except (subprocess.SubprocessError, FileNotFoundError, ValueError):
        return None, False

    audio_format = probe.get("format", {})
    streams = probe.get("streams") or []
    ogg_opus = audio_format.get("format_name") == "ogg" and bool(streams) and all(
        stream.get("codec_type") == "audio" and stream.get("codec_name") == "opus"
        for stream in streams
    )
    try:
        duration = float(audio_format["duration"])
    except (KeyError, ValueError, TypeError):
        return None, ogg_opus
    return (duration if math.isfinite(duration) and duration > 0 else None), ogg_opus


def _input_suffix(mime_type: str | None) -> str:
    lowered = (mime_type or "").lower()
    if "mp4" in lowered or "m4a" in lowered or "aac" in lowered:
        return ".mp4"
    if "ogg" in lowered or "opus" in lowered:
        return ".ogg"
    if "wav" in lowered:
        return ".wav"
    return ".webm"


def transcode_voice(raw: bytes, mime_type: str | None = None) -> bytes:
    if len(raw) > MAX_INPUT_BYTES:
        raise VoiceTranscodeError("AZ4_VOICE_TRANSCODE_FAILED", "input exceeds 16 MB")
    is_ogg = looks_like_ogg(raw)
    suffix = ".ogg" if is_ogg else _input_suffix(mime_type)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"in{suffix}"
        dst = Path(tmp) / "out.ogg"
        src.write_bytes(raw)
        duration, ogg_opus = _probe_audio(str(src))
        if duration is not None and duration > MAX_DURATION_SECONDS:
            raise VoiceTranscodeError("AZ4_VOICE_TRANSCODE_FAILED", "audio exceeds 300 seconds")

        if is_ogg:
            if not ogg_opus or duration is None:
                raise VoiceTranscodeError("AZ4_VOICE_TRANSCODE_FAILED", "invalid Ogg Opus audio")
            return raw

        cmd = [
            "ffmpeg",
            *FFMPEG_ARGS,
            "-i",
            str(src),
            "-t",
            str(MAX_DURATION_SECONDS + 1),
            "-c:a",
            "libopus",
            "-ac",
            "1",
            "-b:a",
            "24k",
            "-application",
            "voip",
            "-f",
            "ogg",
            str(dst),
        ]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                proc.communicate(timeout=ENCODER_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                proc.send_signal(signal.SIGKILL)
                proc.wait()
                raise VoiceTranscodeError("AZ4_VOICE_TRANSCODE_FAILED", "encoder timeout") from None
        except FileNotFoundError as exc:
            raise VoiceTranscodeError("AZ4_VOICE_TRANSCODE_FAILED", "ffmpeg missing") from exc

        if proc.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
            raise VoiceTranscodeError("AZ4_VOICE_TRANSCODE_FAILED", "encoder failed")

        if duration is None:
            # Browser recordings can omit input duration. Validate the encoded duration instead.
            encoded_duration, _ = _probe_audio(str(dst))
            if encoded_duration is None:
                raise VoiceTranscodeError("AZ4_VOICE_TRANSCODE_FAILED", "unknown audio duration")
            if encoded_duration > MAX_DURATION_SECONDS:
                raise VoiceTranscodeError("AZ4_VOICE_TRANSCODE_FAILED", "audio exceeds 300 seconds")

        output = dst.read_bytes()
        if not looks_like_ogg(output):
            raise VoiceTranscodeError("AZ4_VOICE_TRANSCODE_FAILED", "encoder output is not Ogg")
        return output
