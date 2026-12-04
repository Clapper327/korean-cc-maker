"""Focused tests for media conversion and absolute-time chunk preparation."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import wave

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from audio import MediaError, normalize_media, probe_media, read_wav_segment, wav_info
from vad import Chunk, SpeechSegment, detect_speech, make_chunks


def _write_wav(path: Path, seconds: float, sample_rate: int = 16000) -> None:
    frames = round(seconds * sample_rate)
    # Write in blocks, like a long recording, without allocating it at once.
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        remaining = frames
        cursor = 0
        while remaining:
            count = min(remaining, sample_rate)
            positions = (np.arange(count) + cursor) / sample_rate
            samples = (12000 * np.sin(2 * math.pi * 300 * positions)).astype("<i2")
            wav.writeframes(samples.tobytes())
            cursor += count
            remaining -= count


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)

    def test_read_wav_segment_uses_absolute_seek(self):
        path = self.folder / "한글 파일.wav"
        _write_wav(path, 3.0)
        samples, sample_rate = read_wav_segment(path, 1.0, 1.5)
        self.assertEqual(sample_rate, 16000)
        self.assertEqual(samples.dtype, np.float32)
        self.assertEqual(len(samples), 8000)
        self.assertAlmostEqual(float(np.max(samples)), 12000 / 32768, places=2)
        with self.assertRaises(ValueError):
            read_wav_segment(path, 2.0, 3.1)

    def test_read_wav_segment_accepts_wav_end_rounded_to_srt_milliseconds(self):
        path = self.folder / "끝 프레임.wav"
        _write_wav(path, 1.0015)
        samples, _ = read_wav_segment(path, 1.0, 1.002)
        self.assertEqual(len(samples), 24)
        with self.assertRaises(ValueError):
            read_wav_segment(path, 1.0, 1.003)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_mp3_and_mp4_normalization_with_korean_names(self):
        source_wav = self.folder / "발화 원본.wav"
        _write_wav(source_wav, 2.0)
        for extension, codec in (("mp3", "libmp3lame"), ("mp4", "aac")):
            source = self.folder / f"띄어쓰기 영상 {extension}.{extension}"
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(source_wav), "-c:a", codec, str(source)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            probed = probe_media(source)
            self.assertGreater(probed.duration_seconds, 1.9)
            output = self.folder / f"정규화 결과 {extension}.wav"
            normalized = normalize_media(source, output)
            self.assertEqual(normalized.wav_path, output.resolve())
            self.assertEqual(normalized.sample_rate, 16000)
            self.assertAlmostEqual(normalized.duration_seconds, 2.0, delta=0.1)
            self.assertTrue(source.is_file())
            self.assertEqual(wav_info(output)[0], 16000)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_video_with_no_audio_is_rejected(self):
        source = self.folder / "무음 영상.mp4"
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1", "-an", str(source)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.assertRaisesRegex(MediaError, "오디오 트랙"):
            probe_media(source)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_delayed_video_audio_keeps_original_timeline(self):
        source_wav = self.folder / "늦게 시작하는 발화.wav"
        _write_wav(source_wav, 2.0)
        video = self.folder / "3초 뒤 음성.mp4"
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "color=c=black:s=64x64:d=8",
             "-itsoffset", "3", "-i", str(source_wav),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-c:a", "aac", str(video)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.folder / "원본 시각 유지.wav"
        info = normalize_media(video, output)
        self.assertGreater(info.duration_seconds, 4.9)
        leading, _ = read_wav_segment(output, 0.0, 2.5)
        audible, _ = read_wav_segment(output, 3.1, 4.1)
        self.assertLess(float(np.max(np.abs(leading))), 0.01)
        self.assertGreater(float(np.max(np.abs(audible))), 0.1)


class VADTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.wav_path = Path(self.temporary.name) / "긴 파일.wav"
        _write_wav(self.wav_path, 75.0)

    def test_explicit_no_vad_only(self):
        segments = detect_speech(self.wav_path, backend="none")
        self.assertEqual(segments, [SpeechSegment(0, 75)])
        with self.assertRaises(ValueError):
            detect_speech(self.wav_path, backend="unknown")

    def test_absolute_chunks_merge_short_and_bound_long(self):
        segments = [
            SpeechSegment(2, 2.5),
            SpeechSegment(2.8, 4.4),
            SpeechSegment(10, 62),
            SpeechSegment(70, 70.4),
        ]
        chunks = make_chunks(self.wav_path, segments, max_chunk_seconds=20)
        self.assertEqual(chunks[0], Chunk(2, 4.4))
        self.assertEqual(chunks[-1], Chunk(70, 70.4))
        self.assertTrue(all(0 < chunk.duration <= 20 for chunk in chunks))
        self.assertTrue(all(a.end <= b.start for a, b in zip(chunks, chunks[1:])))
        self.assertEqual(chunks[1].start, 10)
        self.assertEqual(chunks[-2].end, 62)

    def test_streamed_silero_events_preserve_absolute_time(self):
        class FakeIterator:
            def __init__(self, model, **kwargs):
                self.current = 0

            def __call__(self, tensor, return_seconds=False):
                self.current += tensor.numel()
                if self.current == 16384:
                    return {"start": 16000}
                if self.current == 32768:
                    return {"end": 32000}
                return None

            def reset_states(self):
                pass

        fake = types.SimpleNamespace(load_silero_vad=lambda: object(), VADIterator=FakeIterator)
        with patch.dict(sys.modules, {"silero_vad": fake}):
            segments = detect_speech(self.wav_path)
        self.assertEqual(segments, [SpeechSegment(1.0, 2.0)])


if __name__ == "__main__":
    unittest.main()
