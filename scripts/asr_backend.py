"""Local ASR backend boundary. The default always uses TeamUNIVA KO beta."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Sequence
import unicodedata

import numpy as np


MODEL_ID = "TeamUNIVA/qwen3_asr_1.7b_ko_beta"
MODEL_REVISION = "442133c30046bb2040ec153bf0bff6f30c3cf71e"


class ASRError(RuntimeError):
    """A model or chunk inference failure that should be shown to the user."""


class ASROutOfMemory(ASRError):
    """CUDA ran out of memory; the caller may retry smaller audio chunks."""


@dataclass(frozen=True)
class ASRResult:
    text: str
    language: str | None
    context: str


def glossary_context(glossary: Sequence[str]) -> str:
    """Build Qwen's vocabulary system context, never a replacement rule."""
    words = [item.strip() for item in glossary if item.strip()]
    return "Vocabulary: " + ", ".join(words) + "." if words else ""


class NativeQwenBackend:
    """The official qwen-asr Transformers runtime with optional context bias.

    A single instance loads one checkpoint once and transcribes independent
    audio chunks. No Whisper, alternate model, cloud service, or text replace
    fallback is provided.
    """

    name = "qwen-asr-native"
    model_id = MODEL_ID
    supports_context = True
    biasing_method = "qwen-asr context system prompt"

    def __init__(
        self,
        *,
        device: str = "cuda:0",
        max_new_tokens: int = 256,
        model_id: str = MODEL_ID,
    ) -> None:
        if max_new_tokens < 32:
            raise ValueError("max_new_tokens must be at least 32")
        if model_id != MODEL_ID:
            raise ASRError("이 Skill은 검증된 TeamUNIVA KO beta 체크포인트만 사용합니다.")
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.model_id = model_id
        self.revision: str = MODEL_REVISION
        self.template_fallback_used: bool | None = None
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def cache_identity(self) -> dict[str, str | int]:
        return {
            "runtime": self.name,
            "model_revision": self.revision,
            "device": self.device,
            "max_new_tokens": self.max_new_tokens,
            "context_format": "Vocabulary: term1, term2.",
        }

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ASRError("qwen-asr 또는 PyTorch가 없습니다. Codex가 로컬 실행 환경을 준비해야 합니다.") from exc
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise ASRError("CUDA GPU를 찾지 못했습니다. NVIDIA 드라이버와 CUDA PyTorch 설치를 확인해 주세요.")
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        try:
            try:
                snapshot = snapshot_download(
                    self.model_id, revision=self.revision, max_workers=4, token=False,
                    allow_patterns=['*.json', '*.txt', '*.jinja', '*.safetensors'],
                )
            except Exception:
                snapshot = snapshot_download(self.model_id, revision=self.revision, local_files_only=True, token=False)
        except Exception as exc:
            raise ASRError(f"KO beta 모델 다운로드 또는 로컬 캐시 확인에 실패했습니다: {exc}") from exc
        try:
            self._model = Qwen3ASRModel.from_pretrained(
                snapshot,
                dtype=dtype,
                device_map=self.device,
                max_inference_batch_size=1,
                max_new_tokens=self.max_new_tokens,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise ASROutOfMemory("KO beta 모델을 GPU에 로드할 VRAM이 부족합니다.") from exc
        except Exception as exc:
            raise ASRError(f"KO beta 모델 로드에 실패했습니다: {exc}") from exc
        # The TeamUNIVA checkpoint currently omits chat_template.json. The
        # official Qwen3-ASR runtime needs this processor metadata to form its
        # audio prompt. Supply the matching official Qwen3-ASR template only;
        # weights and tokenizer remain the TeamUNIVA checkpoint's own files.
        if not self._model.processor.chat_template:
            template_path = Path(__file__).resolve().parents[1] / "assets" / "qwen3_asr_chat_template.json"
            try:
                template = json.loads(template_path.read_text(encoding="utf-8"))["chat_template"]
                tokenizer = self._model.processor.tokenizer
                required_tokens = set(re.findall(r"<\|[^>]+\|>", template))
                unknown = [token for token in required_tokens if tokenizer.convert_tokens_to_ids(token) == tokenizer.unk_token_id]
                if unknown:
                    raise ValueError(f"template token mismatch: {unknown}")
                self._model.processor.chat_template = template
                self.template_fallback_used = True
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ASRError(f"KO beta에 없는 Qwen3-ASR chat template를 복구하지 못했습니다: {exc}") from exc
        else:
            self.template_fallback_used = False
        self.revision = Path(snapshot).name

    def transcribe(self, samples: np.ndarray, sample_rate: int, glossary: Sequence[str] = ()) -> ASRResult:
        if sample_rate != 16000:
            raise ValueError("Qwen ASR chunk sample rate must be 16000 Hz")
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("ASR input must be a nonempty mono waveform")
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        self.load()
        context = glossary_context(glossary)
        try:
            # qwen-asr 0.0.6 accepts "Korean"; "ko" from the model card does
            # not pass its current language validator.
            result = self._model.transcribe(
                audio=(samples, sample_rate), context=context, language="Korean"
            )[0]
            return ASRResult(result.text.strip(), result.language, context)
        except Exception as exc:
            try:
                import torch

                if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                    raise ASROutOfMemory("ASR 청크 처리 중 VRAM이 부족합니다.") from exc
            except ImportError:
                pass
            raise ASRError(f"ASR 추론에 실패했습니다: {exc}") from exc


def _ordered_terms(glossary: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        unicodedata.normalize("NFC", word.strip())
        for word in glossary if isinstance(word, str) and word.strip()
    ))


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SherpaQwenBackend:
    """Verified TeamUNIVA KO beta ONNX export via sherpa-onnx Qwen3-ASR.

    Qwen3 hotwords are supplied to ``from_qwen3_asr`` when the recognizer is
    created. ``create_stream(hotwords=...)`` is a separate transducer-only API
    and must not be used here. A recognizer has one fixed ordered glossary.
    CPU and CUDA were each live-tested with the verified export. Provider
    selection is explicit, with no automatic fallback.
    """

    name = "sherpa-onnx-qwen3-asr"
    model_id = MODEL_ID
    supports_context = True
    biasing_method = "sherpa-onnx Qwen3-ASR prompt hotwords"

    def __init__(
        self,
        *,
        model_dir: str | Path,
        provider: str = "cuda",
        max_new_tokens: int = 256,
        max_total_len: int = 512,
        glossary: Sequence[str] = (),
    ) -> None:
        if provider not in ("cpu", "cuda"):
            raise ValueError("sherpa provider must be cpu or cuda")
        if max_new_tokens < 32 or max_total_len <= max_new_tokens:
            raise ValueError("sherpa max_total_len must exceed max_new_tokens (at least 32)")
        self.provider = provider
        self.device = provider
        self.max_new_tokens = max_new_tokens
        self.max_total_len = max_total_len
        self.revision = MODEL_REVISION
        self.template_fallback_used = None
        self.glossary = _ordered_terms(glossary)
        self.hotwords = ",".join(self.glossary)
        try:
            self.model_dir = Path(model_dir).expanduser().resolve(strict=True)
        except OSError as exc:
            raise ASRError(f"검증된 sherpa KO beta 모델 디렉터리를 찾지 못했습니다: {model_dir}") from exc
        if not self.model_dir.is_dir():
            raise ASRError(f"sherpa KO beta 모델 경로가 디렉터리가 아닙니다: {self.model_dir}")
        try:
            import sherpa_onnx
        except (ImportError, OSError) as exc:
            raise ASRError("sherpa-onnx 1.13.8 로컬 런타임을 불러오지 못했습니다.") from exc
        self._sherpa = sherpa_onnx
        self.runtime_version = str(getattr(sherpa_onnx, "__version__", "unknown"))
        if self.runtime_version.split("+", 1)[0] != "1.13.8":
            raise ASRError(
                f"검증된 sherpa-onnx 1.13.8과 다른 런타임입니다: {self.runtime_version}"
            )
        self._manifest_sha256 = self._verify_manifest()
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _verify_manifest(self) -> str:
        manifest_path = Path(__file__).resolve().parents[1] / "assets" / "sherpa_ko_beta_manifest.json"
        try:
            content = manifest_path.read_bytes()
            manifest = json.loads(content)
            if (
                manifest.get("schema_version") != 1
                or manifest.get("model_id") != MODEL_ID
                or manifest.get("source_revision") != MODEL_REVISION
                or manifest.get("export_backend") != self.name
            ):
                raise ValueError("모델 ID, 원본 revision 또는 export 방식이 일치하지 않습니다")
            files = manifest["files"]
            if not isinstance(files, dict) or not files:
                raise ValueError("ONNX 파일 목록이 비어 있습니다")
            for relative_path, expected in files.items():
                path = (self.model_dir / relative_path).resolve(strict=True)
                if self.model_dir not in path.parents or not path.is_file():
                    raise ValueError(f"모델 파일 경로가 올바르지 않습니다: {relative_path}")
                if path.stat().st_size != expected["bytes"]:
                    raise ValueError(f"모델 파일 크기가 다릅니다: {relative_path}")
                if _file_sha256(path) != expected["sha256"]:
                    raise ValueError(f"모델 파일 해시가 다릅니다: {relative_path}")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ASRError(f"sherpa KO beta 변환 산출물 검증 실패: {exc}") from exc
        return sha256(content).hexdigest()

    def cache_identity(self) -> dict[str, object]:
        return {
            "runtime": self.name,
            "runtime_version": self.runtime_version,
            "model_revision": self.revision,
            "verified_manifest_sha256": self._manifest_sha256,
            "provider": self.provider,
            "max_new_tokens": self.max_new_tokens,
            "max_total_len": self.max_total_len,
            "num_threads": 1,
            "decoding_method": "greedy_search",
            "temperature": 1e-6,
            "top_p": 0.8,
            "seed": 42,
            "hotwords": self.hotwords,
            "hotword_separator": "ASCII comma",
        }

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            self._model = self._sherpa.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=str(self.model_dir / "conv_frontend.onnx"),
                encoder=str(self.model_dir / "encoder.onnx"),
                decoder=str(self.model_dir / "decoder.onnx"),
                tokenizer=str(self.model_dir / "tokenizer"),
                num_threads=1,
                sample_rate=16000,
                feature_dim=128,
                decoding_method="greedy_search",
                provider=self.provider,
                max_total_len=self.max_total_len,
                max_new_tokens=self.max_new_tokens,
                temperature=1e-6,
                top_p=0.8,
                seed=42,
                hotwords=self.hotwords,
            )
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise ASROutOfMemory("sherpa KO beta 모델 로드 중 메모리가 부족합니다.") from exc
            raise ASRError(f"sherpa KO beta 모델 로드에 실패했습니다 ({self.provider}): {exc}") from exc

    def transcribe(self, samples: np.ndarray, sample_rate: int, glossary: Sequence[str] = ()) -> ASRResult:
        if sample_rate != 16000:
            raise ValueError("sherpa Qwen3-ASR chunk sample rate must be 16000 Hz")
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("ASR input must be a nonempty mono waveform")
        if _ordered_terms(glossary) != self.glossary:
            raise ASRError("sherpa hotword 단어장은 모델 로드 전에 정해져야 합니다. 새 backend를 생성해 주세요.")
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        self.load()
        try:
            stream = self._model.create_stream()
            stream.accept_waveform(sample_rate, samples)
            self._model.decode_stream(stream)
            return ASRResult(stream.result.text.strip(), None, self.hotwords)
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise ASROutOfMemory("sherpa ASR 청크 처리 중 메모리가 부족합니다.") from exc
            raise ASRError(f"sherpa ASR 추론에 실패했습니다: {exc}") from exc
