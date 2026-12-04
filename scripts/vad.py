"""Streaming Silero VAD and bounded, absolute-time ASR chunks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping, Sequence
import wave

import numpy as np

if __package__:
    from .audio import MediaError, wav_info
else:
    from audio import MediaError, wav_info


@dataclass(frozen=True, order=True)
class SpeechSegment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True, order=True)
class Chunk:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


class VADError(RuntimeError):
    """Voice activity detection could not run as configured."""


def _combine_overlaps(segments: Sequence[SpeechSegment], duration: float) -> list[SpeechSegment]:
    clean: list[SpeechSegment] = []
    for segment in sorted(segments):
        start = max(0.0, min(duration, float(segment.start)))
        end = max(0.0, min(duration, float(segment.end)))
        if not (math.isfinite(start) and math.isfinite(end)):
            raise VADError("VAD가 유효하지 않은 시간을 반환했습니다.")
        if end <= start:
            continue
        if clean and start <= clean[-1].end:
            clean[-1] = SpeechSegment(clean[-1].start, max(clean[-1].end, end))
        else:
            clean.append(SpeechSegment(start, end))
    return clean


def detect_speech(
    wav_path: str | Path,
    *,
    backend: str = "silero",
    threshold: float = 0.5,
    min_silence_ms: int = 200,
    speech_pad_ms: int = 80,
) -> list[SpeechSegment]:
    """Detect speech in a normalized WAV without loading the full recording.

    Silero sees consecutive 512-sample (32 ms) frames. Its recurrent state is
    reset for each call/file. The only non-VAD mode is an explicit ``none``;
    missing Silero or a load failure never silently transcribes all audio.
    """
    sample_rate, frame_count, duration = wav_info(wav_path)
    if backend == "none":
        return [SpeechSegment(0.0, duration)]
    if backend != "silero":
        raise ValueError(f"지원하지 않는 VAD backend: {backend}")
    if not 0 < threshold < 1:
        raise ValueError("threshold는 0과 1 사이여야 합니다.")
    if min_silence_ms < 0 or speech_pad_ms < 0:
        raise ValueError("VAD 시간 옵션은 음수일 수 없습니다.")
    try:
        import torch
        from silero_vad import VADIterator, load_silero_vad
    except ImportError as exc:
        raise VADError("Silero VAD를 사용할 수 없습니다. 현재 Python 환경에 silero-vad를 설치해 주세요.") from exc

    try:
        model = load_silero_vad()
        iterator = VADIterator(
            model,
            threshold=threshold,
            sampling_rate=sample_rate,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
    except Exception as exc:
        raise VADError(f"Silero VAD 모델을 시작하지 못했습니다: {exc}") from exc

    current_start: int | None = None
    detected: list[SpeechSegment] = []
    try:
        with wave.open(str(wav_path), "rb") as wav, torch.inference_mode():
            while True:
                data = wav.readframes(512)
                if not data:
                    break
                samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                if samples.size < 512:
                    samples = np.pad(samples, (0, 512 - samples.size))
                event = iterator(torch.from_numpy(samples), return_seconds=False)
                if event is None:
                    continue
                if "start" in event:
                    current_start = int(event["start"])
                if "end" in event and current_start is not None:
                    end_frame = min(frame_count, int(event["end"]))
                    if end_frame > current_start:
                        detected.append(SpeechSegment(current_start / sample_rate, end_frame / sample_rate))
                    current_start = None
        if current_start is not None and frame_count > current_start:
            detected.append(SpeechSegment(current_start / sample_rate, duration))
        iterator.reset_states()
    except (OSError, RuntimeError, ValueError) as exc:
        raise VADError(f"Silero VAD 처리에 실패했습니다: {wav_path}: {exc}") from exc
    return _combine_overlaps(detected, duration)


def _to_segment(value: SpeechSegment | Mapping[str, float]) -> SpeechSegment:
    if isinstance(value, SpeechSegment):
        return value
    return SpeechSegment(float(value["start"]), float(value["end"]))


def _split_bounded(start: float, end: float, maximum: float) -> list[Chunk]:
    count = math.ceil((end - start) / maximum)
    return [
        Chunk(start + (end - start) * index / count, start + (end - start) * (index + 1) / count)
        for index in range(count)
    ]


def make_chunks(
    wav_path: str | Path,
    speech_segments: Sequence[SpeechSegment | Mapping[str, float]] | None = None,
    *,
    backend: str = "silero",
    max_chunk_seconds: float = 20.0,
    min_chunk_seconds: float = 1.5,
    merge_gap_seconds: float = 0.45,
    short_merge_gap_seconds: float = 1.5,
) -> list[Chunk]:
    """Merge nearby speech, then split any long run into independent chunks.

    Starts and ends remain absolute offsets from the original media. Isolated
    short speech is retained; dropping it would lose audible words. A very long
    continuous run is divided evenly, avoiding a tiny last chunk.
    """
    _, _, duration = wav_info(wav_path)
    if not (0 < min_chunk_seconds <= max_chunk_seconds):
        raise ValueError("청크 길이는 0보다 크고 min <= max여야 합니다.")
    if merge_gap_seconds < 0 or short_merge_gap_seconds < merge_gap_seconds:
        raise ValueError("청크 병합 간격이 올바르지 않습니다.")
    if speech_segments is None:
        speech_segments = detect_speech(wav_path, backend=backend)
    segments = _combine_overlaps([_to_segment(item) for item in speech_segments], duration)
    if not segments:
        return []

    groups: list[SpeechSegment] = []
    current = segments[0]
    for segment in segments[1:]:
        gap = segment.start - current.end
        allowable_gap = short_merge_gap_seconds if current.duration < min_chunk_seconds else merge_gap_seconds
        if gap <= allowable_gap and segment.end - current.start <= max_chunk_seconds:
            current = SpeechSegment(current.start, segment.end)
        else:
            groups.append(current)
            current = segment
    groups.append(current)

    chunks: list[Chunk] = []
    for group in groups:
        chunks.extend(_split_bounded(group.start, group.end, max_chunk_seconds))
    return chunks
