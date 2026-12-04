"""Local, bounded-memory media preparation for Korean transcription."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave


SUPPORTED_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".aac", ".flac",
    ".mp4", ".mov", ".mkv",
}


class MediaError(RuntimeError):
    """A source file cannot be decoded or normalized locally."""


@dataclass(frozen=True)
class MediaInfo:
    source_path: Path
    duration_seconds: float
    sample_rate: int
    channels: int
    audio_stream_index: int
    wav_path: Path | None = None


def _executable(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise MediaError(f"{name} 실행 파일을 찾을 수 없습니다. FFmpeg를 설치하고 PATH에 추가해 주세요.")
    return executable


def _positive_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def probe_media(source: str | Path) -> MediaInfo:
    """Check a supported input and find its first audio stream with ffprobe."""
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise MediaError(f"입력 파일을 찾을 수 없습니다: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise MediaError(f"지원하지 않는 입력 형식입니다: {path.suffix or '(확장자 없음)'}")
    if path.stat().st_size == 0:
        raise MediaError(f"입력 파일이 비어 있습니다: {path}")

    command = [
        _executable("ffprobe"), "-v", "error", "-show_format", "-show_streams",
        "-of", "json", "-protocol_whitelist", "file", str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        detail = result.stderr.strip() or "알 수 없는 디코딩 오류"
        raise MediaError(f"미디어를 읽지 못했습니다: {path}\nffprobe: {detail}")
    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe 결과를 해석하지 못했습니다: {path}") from exc
    streams = metadata.get("streams") or []
    audio_stream = next((item for item in streams if item.get("codec_type") == "audio"), None)
    if audio_stream is None:
        raise MediaError(f"오디오 트랙이 없습니다: {path}")
    duration = _positive_float(audio_stream.get("duration")) or _positive_float(
        (metadata.get("format") or {}).get("duration")
    )
    if duration is None:
        raise MediaError(f"오디오 길이를 확인할 수 없습니다: {path}")
    sample_rate = int(audio_stream.get("sample_rate") or 0)
    channels = int(audio_stream.get("channels") or 0)
    if sample_rate <= 0 or channels <= 0:
        raise MediaError(f"오디오 형식 정보가 올바르지 않습니다: {path}")
    return MediaInfo(path, duration, sample_rate, channels, int(audio_stream["index"]))


def wav_info(wav_path: str | Path) -> tuple[int, int, float]:
    """Return (sample_rate, frame_count, seconds) for normalized mono PCM16 WAV."""
    path = Path(wav_path)
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frames = wav.getnframes()
            compression = wav.getcomptype()
    except (OSError, EOFError, wave.Error) as exc:
        raise MediaError(f"정규화된 WAV를 읽지 못했습니다: {path}: {exc}") from exc
    if channels != 1 or width != 2 or sample_rate != 16000 or compression != "NONE":
        raise MediaError(f"16 kHz 모노 PCM16 WAV가 아닙니다: {path}")
    if frames <= 0:
        raise MediaError(f"WAV에 오디오 데이터가 없습니다: {path}")
    return sample_rate, frames, frames / sample_rate


def normalize_media(
    source: str | Path,
    output_wav: str | Path,
    *,
    sample_rate: int = 16000,
) -> MediaInfo:
    """Stream-decode a media file to a new mono PCM16 WAV; never modify input.

    ffmpeg writes a temporary sibling first, so a failed decode cannot leave a
    plausible output that a later resume would mistake for complete audio.
    """
    if sample_rate != 16000:
        raise ValueError("현재 VAD/ASR 입력은 16 kHz만 지원합니다.")
    info = probe_media(source)
    destination = Path(output_wav).expanduser().resolve()
    if destination.suffix.lower() != ".wav":
        raise MediaError("정규화 출력 파일의 확장자는 .wav여야 합니다.")
    if destination == info.source_path:
        raise MediaError("원본 파일을 덮어쓸 수 없습니다.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=destination.stem + ".", suffix=".wav", delete=False
    ) as temporary:
        temp_path = Path(temporary.name)
    try:
        command = [
            _executable("ffmpeg"), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-protocol_whitelist", "file", "-i", str(info.source_path), "-map", f"0:{info.audio_stream_index}",
            "-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le",
            "-af", "aresample=first_pts=0",
            "-f", "wav", str(temp_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            detail = result.stderr.strip() or "알 수 없는 디코딩 오류"
            raise MediaError(f"오디오 추출에 실패했습니다: {info.source_path}\nffmpeg: {detail}")
        actual_rate, _, duration = wav_info(temp_path)
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)
    return MediaInfo(
        source_path=info.source_path,
        duration_seconds=duration,
        sample_rate=actual_rate,
        channels=1,
        audio_stream_index=info.audio_stream_index,
        wav_path=destination,
    )


def read_wav_segment(wav_path: str | Path, start: float, end: float):
    """Read only [start, end) from a normalized WAV as float32 samples.

    Returns ``(numpy.ndarray, sample_rate)``. Times are absolute within WAV.
    """
    import numpy as np

    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError("유효한 시작/종료 시간이 필요합니다.")
    path = Path(wav_path)
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or sample_rate != 16000 or wav.getcomptype() != "NONE":
            raise MediaError(f"16 kHz 모노 PCM16 WAV가 아닙니다: {path}")
        frame_count = wav.getnframes()
        start_frame = round(start * sample_rate)
        end_frame = round(end * sample_rate)
        rounded_wav_end = round(frame_count * 1000 / sample_rate) / 1000
        if end_frame > frame_count and end == rounded_wav_end:
            # SRT timestamps can round the true end of the WAV up by half a millisecond.
            end_frame = frame_count
        if start_frame >= frame_count or end_frame > frame_count or end_frame <= start_frame:
            raise ValueError(f"WAV 범위를 벗어난 구간입니다: {start:.3f}~{end:.3f}초")
        wav.setpos(start_frame)
        data = wav.readframes(end_frame - start_frame)
    samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size != end_frame - start_frame:
        raise MediaError(f"WAV 구간을 끝까지 읽지 못했습니다: {path}")
    return samples, sample_rate
