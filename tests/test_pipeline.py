import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asr_backend import ASRError, ASROutOfMemory, ASRResult, NativeQwenBackend
from finalize import finalize
from request import parse_request_text
from review import init_review, next_block, update_review
from srt import Cue, read_srt, write_srt
import transcribe


class FakeBackend:
    model_id = "TeamUNIVA/qwen3_asr_1.7b_ko_beta"
    name = "fake-test-backend"
    template_fallback_used = False
    is_loaded = True
    calls = 0

    def __init__(self, **kwargs):
        self.revision = "test-revision"

    def load(self):
        pass

    def transcribe(self, samples, sample_rate, glossary=()):
        type(self).calls += 1
        return ASRResult("방열판을 설치했습니다.", "Korean", ", ".join(glossary))


class PipelineTests(unittest.TestCase):
    def _wav(self, path: Path, seconds: int):
        audio = np.zeros(seconds * 16000, dtype=np.int16)
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(audio.tobytes())

    def _args(self, source: Path, output: Path, request_file=None):
        return argparse.Namespace(input=str(source), output_dir=str(output), cache_dir=str(output / "cache"),
                                  request_file=str(request_file) if request_file else None,
                                  glossary=[], vad="none", device="cuda:0", max_chunk_seconds=20.0,
                                  max_new_tokens=256)

    def test_request_inline_and_multiline(self):
        parsed = parse_request_text("이 파일 전사해줘. 단어장: 방열판, 열전소자\n자막 길이: 25자")
        self.assertEqual(parsed.glossary, ("방열판", "열전소자"))
        self.assertEqual(parsed.target_chars, 25)

    def test_long_chunk_resume_and_glossary_invalidation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "긴 한국어 파일.wav"
            output = root / "out"
            self._wav(source, 45)
            FakeBackend.calls = 0
            with patch.object(transcribe, "NativeQwenBackend", FakeBackend):
                first = transcribe.run(self._args(source, output))
                self.assertEqual(first["chunks_total"], 3)
                self.assertEqual(FakeBackend.calls, 3)
                second = transcribe.run(self._args(source, output))
                self.assertEqual(FakeBackend.calls, 3)
                self.assertEqual(second["chunks_cache_hits"], 3)
                request = root / "request.txt"
                request.write_text("단어장: 방열판", encoding="utf-8")
                third = transcribe.run(self._args(source, output, request))
                self.assertEqual(FakeBackend.calls, 6)
                self.assertEqual(third["glossary"], ["방열판"])
            cues = read_srt(output / "긴 한국어 파일.raw.srt")
            self.assertEqual(len(cues), 3)
            self.assertEqual([cue.start_ms for cue in cues], [0, 15000, 30000])
            self.assertEqual(cues[-1].end_ms, 45000)

    def test_optional_sherpa_selector_and_cache_are_separate(self):
        class FakeSherpaBackend(FakeBackend):
            name = "sherpa-onnx-qwen3-asr"
            biasing_method = "sherpa-onnx Qwen3-ASR prompt hotwords"
            calls = 0

            def __init__(self, **kwargs):
                self.revision = "test-revision"
                self.device = kwargs["provider"]
                self.glossary = tuple(kwargs["glossary"])
                self.template_fallback_used = None
                self.model_dir = str(kwargs["model_dir"])

            def cache_identity(self):
                return {"runtime": self.name, "provider": self.device,
                        "artifact": self.model_dir, "hotwords": list(self.glossary)}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "선택형 모델.wav"
            output = root / "out"
            self._wav(source, 3)
            args = self._args(source, output)
            request = root / "request.txt"
            request.write_text("단어장: 방열판", encoding="utf-8")
            args.request_file = str(request)
            FakeBackend.calls = 0
            FakeSherpaBackend.calls = 0
            with patch.object(transcribe, "NativeQwenBackend", FakeBackend):
                native = transcribe.run(args)
            args.backend = "sherpa"
            args.sherpa_model_dir = str(root / "verified-export")
            args.sherpa_provider = "cpu"
            with patch.object(transcribe, "SherpaQwenBackend", FakeSherpaBackend):
                sherpa = transcribe.run(args)
                resumed = transcribe.run(args)
            self.assertEqual(native["asr_backend"], "fake-test-backend")
            self.assertEqual(sherpa["asr_backend"], "sherpa-onnx-qwen3-asr")
            self.assertEqual(sherpa["biasing_method"], FakeSherpaBackend.biasing_method)
            self.assertEqual(sherpa["chunks_cache_hits"], 0)
            self.assertEqual(resumed["chunks_cache_hits"], 1)
            self.assertEqual(FakeBackend.calls, 1)
            self.assertEqual(FakeSherpaBackend.calls, 1)
            self.assertEqual(sherpa["backend_identity"]["provider"], "cpu")

    def test_first_inference_oom_splits_but_model_load_oom_stops(self):
        class FirstInferenceOOM(FakeBackend):
            calls = 0

            def transcribe(self, samples, sample_rate, glossary=()):
                type(self).calls += 1
                if type(self).calls == 1:
                    raise ASROutOfMemory("simulated inference OOM")
                return ASRResult("전사 결과입니다.", "Korean", "")

        class ModelLoadOOM(FakeBackend):
            calls = 0
            is_loaded = False
            device = "cuda:0"

            def transcribe(self, samples, sample_rate, glossary=()):
                type(self).calls += 1
                raise ASROutOfMemory("simulated model load OOM")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "OOM 확인.wav"
            self._wav(source, 12)
            output = root / "inference-output"
            args = self._args(source, output)
            with patch.object(transcribe, "NativeQwenBackend", FirstInferenceOOM):
                first = transcribe.run(args)
                self.assertEqual(first["chunks_total"], 1)
                self.assertEqual(FirstInferenceOOM.calls, 3)
                self.assertEqual(len(read_srt(output / "OOM 확인.raw.srt")), 2)
                resumed = transcribe.run(args)
                self.assertEqual(resumed["chunks_cache_hits"], 2)
                self.assertEqual(FirstInferenceOOM.calls, 3)

            args.output_dir = str(root / "model-output")
            args.cache_dir = str(root / "model-output" / "cache")
            with patch.object(transcribe, "NativeQwenBackend", ModelLoadOOM):
                with self.assertRaisesRegex(ASROutOfMemory, "model load"):
                    transcribe.run(args)
                self.assertEqual(ModelLoadOOM.calls, 1)

    def test_reviewed_final_preserves_raw_and_timing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "예시.raw.srt"
            final = root / "예시.final.srt"
            write_srt([Cue(1, 1000, 5000, "방열반을 설치했습니다."),
                       Cue(2, 5000, 9000, "저는 사실 이 부분을 다시 확인하고 싶어요.")], raw)
            original = raw.read_bytes()
            edits = root / "edits.json"
            edits.write_text(json.dumps({"edits": {"1": "방열판을 설치했습니다."}}, ensure_ascii=False), encoding="utf-8")
            review = root / "예시.review.json"
            init_review(raw, review)
            first, last = next_block(raw, review, root / "block.txt", block_size=1)
            self.assertEqual((first, last), (1, 1))
            update_review(raw, review, 1, block_edits_path=edits)
            with self.assertRaisesRegex(ValueError, "미완료"):
                finalize(raw, final, review_path=review)
            first, last = next_block(raw, review, root / "block.txt", block_size=1)
            self.assertEqual((first, last), (2, 2))
            update_review(raw, review, 2)
            metadata = root / "예시.transcription.json"
            metadata.write_text(json.dumps({"duration_seconds": 9, "suggested_subtitle_chars": 25,
                                            "cues": []}), encoding="utf-8")
            result = finalize(raw, final, review_path=review, metadata_path=metadata)
            self.assertEqual(raw.read_bytes(), original)
            self.assertEqual(result["edited_cues"], 1)
            cues = read_srt(final)
            self.assertEqual(cues[0].text, "방열판을 설치했습니다.")
            self.assertEqual(cues[-1].end_ms, 9000)
            self.assertIn("다시 확인하고", " ".join(cue.text for cue in cues))


if __name__ == "__main__":
    unittest.main()
