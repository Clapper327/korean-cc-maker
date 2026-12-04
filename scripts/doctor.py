"""Quick local prerequisites check for the Codex transcription workflow."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import shutil


def check() -> dict[str, object]:
    packages = {}
    for name in ("torch", "qwen-asr", "transformers", "silero-vad", "hf_xet", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    cuda = False
    gpu = None
    try:
        import torch

        cuda = torch.cuda.is_available()
        gpu = torch.cuda.get_device_name(0) if cuda else None
    except ImportError:
        pass
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    template = Path(__file__).resolve().parents[1] / "assets" / "qwen3_asr_chat_template.json"
    issues = []
    if not cuda:
        issues.append("CUDA PyTorch GPU를 사용할 수 없습니다.")
    if not ffmpeg or not ffprobe:
        issues.append("FFmpeg 또는 ffprobe가 PATH에 없습니다.")
    for name in ("qwen-asr", "silero-vad"):
        if packages[name] is None:
            issues.append(f"Python 패키지 {name}이 없습니다.")
    if not template.is_file():
        issues.append("Qwen3-ASR chat template asset이 없습니다.")
    return {"ready": not issues, "cuda": cuda, "gpu": gpu, "ffmpeg": ffmpeg,
            "ffprobe": ffprobe, "packages": packages, "issues": issues}


if __name__ == "__main__":
    result = check()
    print(json.dumps(result, ensure_ascii=True, indent=2))
    raise SystemExit(0 if result["ready"] else 1)
