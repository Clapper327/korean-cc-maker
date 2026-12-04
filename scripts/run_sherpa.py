"""Internal launcher for the optional local sherpa-onnx KO beta backend.

Codex calls this instead of asking the user to configure CUDA DLL paths. The
verified ONNX model is still read by transcribe.py; this process only prepares
the local Python and Windows DLL search paths, then exits with its status.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


_CUDA_DLLS = {
    "cuda_runtime": "cudart64_12.dll",
    "cublas": "cublasLt64_12.dll",
    "cufft": "cufft64_11.dll",
    "cudnn": "cudnn64_9.dll",
}


def _provider(arguments: list[str]) -> str:
    if "--sherpa-provider" in arguments:
        position = arguments.index("--sherpa-provider")
        if position + 1 >= len(arguments):
            raise ValueError("--sherpa-provider 뒤에 cuda 또는 cpu가 필요합니다")
        return arguments[position + 1]
    for item in arguments:
        if item.startswith("--sherpa-provider="):
            return item.partition("=")[2]
    return "cuda"


def _dll_directory(skill_root: Path, component: str, filename: str) -> Path:
    candidates = [skill_root / "runtime" / "nvidia" / component / "bin"]
    candidates.extend(Path(entry) / "nvidia" / component / "bin" for entry in sys.path if entry)
    for path in candidates:
        if (path / filename).is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"sherpa CUDA 런타임 파일 {filename}을 찾지 못했습니다. "
        "Codex가 NVIDIA CUDA 12.8/cuDNN 9 로컬 패키지를 준비해야 합니다."
    )


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--backend" in arguments or any(item.startswith("--backend=") for item in arguments):
        raise ValueError("run_sherpa.py는 이미 sherpa backend를 선택합니다")
    skill_root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    runtime = skill_root / "runtime"
    if (runtime / "sherpa_onnx" / "__init__.py").is_file():
        prior = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = str(runtime) + (os.pathsep + prior if prior else "")
    if _provider(arguments) == "cuda" and os.name == "nt":
        directories = [
            _dll_directory(skill_root, component, filename)
            for component, filename in _CUDA_DLLS.items()
        ]
        environment["PATH"] = os.pathsep.join(str(path) for path in directories) + os.pathsep + environment.get("PATH", "")
    environment.setdefault("PYTHONIOENCODING", "utf-8")
    script = skill_root / "scripts" / "transcribe.py"
    return subprocess.call([sys.executable, str(script), *arguments, "--backend", "sherpa"], env=environment)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"sherpa 실행 준비 실패: {error}", file=sys.stderr)
        raise SystemExit(2)
