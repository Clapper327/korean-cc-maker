"""Internal local-ASR runner called by the Codex Korean transcription Skill.

This command writes raw material only. The active Codex chat performs the
conservative review and calls finalize.py for the final SRT.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import unicodedata

from asr_backend import ASRError, ASROutOfMemory, NativeQwenBackend, SherpaQwenBackend
from audio import MediaError, normalize_media, probe_media, read_wav_segment, wav_info
from cache import ChunkCache, input_identity
from request import parse_request_text
from srt import Cue, validate_cues, write_srt
from vad import Chunk, SpeechSegment, VADError, detect_speech, make_chunks


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                     prefix=f".{path.stem}.", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


class RunLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **details: Any) -> None:
        record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        body = json.dumps(record, ensure_ascii=False)
        print(json.dumps(record, ensure_ascii=True), flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(body + "\n")


def _preprocess_dir(cache_root: Path, source: Path) -> Path:
    fingerprint = {"source": input_identity(source), "audio_format": "mono_pcm16_16khz_first_pts_0", "version": 2}
    return cache_root / "media" / sha256(_json_bytes(fingerprint)).hexdigest()


def _normalized(source: Path, location: Path, logger: RunLogger) -> tuple[Path, float]:
    destination = location / "normalized.wav"
    if destination.exists():
        try:
            _, _, duration = wav_info(destination)
            logger.emit("normalized_cache_hit", duration_seconds=duration)
            return destination, duration
        except MediaError:
            destination.unlink(missing_ok=True)
    logger.emit("normalize_started", input=str(source))
    info = normalize_media(source, destination)
    logger.emit("normalize_completed", duration_seconds=info.duration_seconds)
    return destination, info.duration_seconds


def _speech_segments(wav: Path, location: Path, vad_backend: str, logger: RunLogger) -> list[SpeechSegment]:
    settings = {"backend": vad_backend, "threshold": 0.5, "fallback_threshold": 0.35,
                "min_silence_ms": 200, "speech_pad_ms": 80, "version": 1}
    manifest = location / "vad.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if data.get("settings") == settings:
                segments = [SpeechSegment(float(item[0]), float(item[1])) for item in data["segments"]]
                logger.emit("vad_cache_hit", segments=len(segments))
                return segments
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            pass
    logger.emit("vad_started", backend=vad_backend)
    if vad_backend == "none":
        segments = detect_speech(wav, backend="none")
        actual_threshold = None
    else:
        segments = detect_speech(wav, threshold=0.5)
        actual_threshold = 0.5
        if not segments:
            logger.emit("vad_retry", threshold=0.35)
            segments = detect_speech(wav, threshold=0.35)
            actual_threshold = 0.35
    if not segments:
        raise VADError("발화 구간을 찾지 못했습니다. 파일의 오디오를 확인해 주세요.")
    _write_json(manifest, {"settings": settings, "actual_threshold": actual_threshold,
                           "segments": [[item.start, item.end] for item in segments]})
    logger.emit("vad_completed", segments=len(segments), threshold=actual_threshold)
    return segments


def _split_chunk(chunk: Chunk) -> tuple[Chunk, Chunk]:
    middle = (chunk.start + chunk.end) / 2
    return Chunk(chunk.start, middle), Chunk(middle, chunk.end)


def _transcribe_chunk(
    chunk: Chunk, wav: Path, backend: NativeQwenBackend | SherpaQwenBackend, cache: ChunkCache,
    glossary: tuple[str, ...], logger: RunLogger, *, depth: int = 0,
) -> list[dict[str, Any]]:
    start_ms, end_ms = round(chunk.start * 1000), round(chunk.end * 1000)
    samples, sample_rate = read_wav_segment(wav, chunk.start, chunk.end)
    audio_digest = sha256(samples.tobytes()).hexdigest()
    saved = cache.load(start_ms, end_ms, audio_sha256=audio_digest)
    if saved is not None:
        children = (saved.get("extra") or {}).get("children")
        if children:
            logger.emit("chunk_split_cache_hit", start_ms=start_ms, end_ms=end_ms)
            return [part for pair in children for part in _transcribe_chunk(
                Chunk(float(pair[0]), float(pair[1])), wav, backend, cache, glossary, logger, depth=depth + 1
            )]
        logger.emit("chunk_cache_hit", start_ms=start_ms, end_ms=end_ms)
        return [{"start_ms": start_ms, "end_ms": end_ms, "text": saved["text"], "cached": True}]
    logger.emit("chunk_started", start_ms=start_ms, end_ms=end_ms, depth=depth)
    needs_load = not backend.is_loaded
    if needs_load:
        logger.emit("model_load_started", model_id=backend.model_id, device=backend.device)
    try:
        result = backend.transcribe(samples, sample_rate, glossary)
        if needs_load:
            logger.emit("model_load_completed", revision=backend.revision)
    except ASROutOfMemory as exc:
        # The first chunk may load successfully and then exhaust VRAM during
        # generation.  Inspect the backend's current state instead of the
        # pre-call flag, which also covers that first-chunk inference failure.
        if not backend.is_loaded or depth >= 2 or chunk.duration < 8:
            logger.emit("chunk_failed", start_ms=start_ms, end_ms=end_ms, error=str(exc))
            raise
        left, right = _split_chunk(chunk)
        pairs = [[left.start, left.end], [right.start, right.end]]
        logger.emit("chunk_oom_split", start_ms=start_ms, end_ms=end_ms, children=pairs)
        # The parent record is a marker; child records hold the real text.
        cache.save(start_ms, end_ms, "", audio_sha256=audio_digest, extra={"children": pairs})
        return (_transcribe_chunk(left, wav, backend, cache, glossary, logger, depth=depth + 1)
                + _transcribe_chunk(right, wav, backend, cache, glossary, logger, depth=depth + 1))
    except ASRError as exc:
        logger.emit("chunk_failed", start_ms=start_ms, end_ms=end_ms, error=str(exc))
        raise
    cache.save(start_ms, end_ms, result.text, audio_sha256=audio_digest,
               extra={"language": result.language, "context": result.context})
    logger.emit("chunk_completed", start_ms=start_ms, end_ms=end_ms, characters=len(result.text))
    return [{"start_ms": start_ms, "end_ms": end_ms, "text": result.text, "cached": False}]


def run(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else source.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else output_dir / ".transcription-cache"
    logger = RunLogger(cache_root / "run.log")
    logger.emit("run_started", input=str(source), output_dir=str(output_dir))
    probe_media(source)
    options = parse_request_text(Path(args.request_file).read_text(encoding="utf-8-sig")) if args.request_file else parse_request_text("")
    glossary = tuple(dict.fromkeys(
        unicodedata.normalize("NFC", word.strip())
        for word in (*options.glossary, *args.glossary) if word.strip()
    ))
    logger.emit("run_options", glossary=list(glossary), suggested_subtitle_chars=options.target_chars)

    media_dir = _preprocess_dir(cache_root, source)
    media_dir.mkdir(parents=True, exist_ok=True)
    wav, duration = _normalized(source, media_dir, logger)
    speech = _speech_segments(wav, media_dir, args.vad, logger)
    chunks = make_chunks(wav, speech, max_chunk_seconds=args.max_chunk_seconds)
    if not chunks:
        raise VADError("전사할 발화 구간이 없습니다.")
    logger.emit("chunks_ready", count=len(chunks), total_speech_seconds=round(sum(c.duration for c in chunks), 2))

    backend_name = getattr(args, "backend", "native")
    if backend_name == "native":
        backend = NativeQwenBackend(device=args.device, max_new_tokens=args.max_new_tokens)
    elif backend_name == "sherpa":
        model_dir = getattr(args, "sherpa_model_dir", None) or (
            Path(__file__).resolve().parents[1] / "models" / "sherpa-ko-beta"
        )
        backend = SherpaQwenBackend(
            model_dir=model_dir,
            provider=getattr(args, "sherpa_provider", "cuda"),
            max_new_tokens=args.max_new_tokens,
            glossary=glossary,
        )
    else:
        raise ValueError(f"지원하지 않는 ASR backend: {backend_name}")
    identity_method = getattr(backend, "cache_identity", None)
    backend_identity = identity_method() if callable(identity_method) else {
        "runtime": backend.name, "model_revision": backend.revision,
    }
    cache = ChunkCache(cache_root / "chunks", source, backend.model_id, backend.name,
                       revision=backend.revision, glossary=glossary,
                       options={"sample_rate": 16000, "vad": args.vad,
                                "max_chunk_seconds": args.max_chunk_seconds,
                                "max_new_tokens": args.max_new_tokens,
                                "backend_identity": backend_identity})

    records: list[dict[str, Any]] = []
    for number, chunk in enumerate(chunks, start=1):
        logger.emit("chunk_progress", chunk=number, total=len(chunks))
        records.extend(_transcribe_chunk(chunk, wav, backend, cache, glossary, logger))
    nonempty = [record for record in records if record["text"].strip()]
    if not nonempty:
        raise ASRError("ASR이 모든 발화 구간에 빈 결과를 반환했습니다. 입력 음성 또는 모델을 확인해 주세요.")

    cues: list[Cue] = []
    cue_meta: list[dict[str, Any]] = []
    for record in nonempty:
        index = len(cues) + 1
        start_ms, end_ms = record["start_ms"], record["end_ms"]
        pauses = [round((left.end + right.start) * 500) for left, right in zip(speech, speech[1:])
                  if left.end < right.start and start_ms < (left.end + right.start) * 500 < end_ms]
        cues.append(Cue(index, start_ms, end_ms, record["text"].strip()))
        cue_meta.append({"index": index, "start_ms": start_ms, "end_ms": end_ms,
                         "cached": record["cached"], "pause_points_ms": pauses})
    if cues[-1].end_ms > round(duration * 1000) + 1:
        raise ValueError("마지막 자막이 원본 오디오 길이를 벗어났습니다.")
    issues = validate_cues(cues)
    for issue in issues:
        if "unusually long text" in issue:
            logger.emit("srt_length_warning", detail=issue)
        else:
            raise ValueError(f"raw SRT 검증 실패: {issue}")

    stem = source.stem
    raw_srt = output_dir / f"{stem}.raw.srt"
    raw_txt = output_dir / f"{stem}.raw.txt"
    metadata_path = output_dir / f"{stem}.transcription.json"
    write_srt(cues, raw_srt)
    raw_txt.write_text("\n".join(cue.text for cue in cues) + "\n", encoding="utf-8")
    metadata = {
        "schema_version": 1,
        "source": str(source), "source_identity": input_identity(source),
        "duration_seconds": duration, "model_id": backend.model_id,
        "model_revision": backend.revision, "asr_backend": backend.name,
        "official_chat_template_fallback": backend.template_fallback_used,
        "backend_identity": backend_identity,
        "biasing_method": getattr(backend, "biasing_method", "qwen-asr context system prompt") if glossary else "none",
        "glossary": list(glossary), "suggested_subtitle_chars": options.target_chars,
        "vad_backend": args.vad, "chunks_total": len(chunks),
        "chunks_cache_hits": sum(bool(item["cached"]) for item in records),
        "empty_chunks": len(records) - len(nonempty), "cues": cue_meta,
        "raw_srt": str(raw_srt), "raw_txt": str(raw_txt),
    }
    _write_json(metadata_path, metadata)
    logger.emit("run_completed", raw_srt=str(raw_srt), cues=len(cues), cache_hits=metadata["chunks_cache_hits"])
    return metadata


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Internal local KO beta ASR runner for Codex")
    parser.add_argument("input", help="input audio or video file")
    parser.add_argument("--output-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--request-file", help="UTF-8 copy of the user's chat request, created by Codex")
    parser.add_argument("--glossary", action="append", default=[], help="extra vocabulary term, repeatable")
    parser.add_argument("--backend", choices=("native", "sherpa"), default="native")
    parser.add_argument("--sherpa-model-dir", help="override the Skill's verified models/sherpa-ko-beta directory")
    parser.add_argument("--sherpa-provider", choices=("cpu", "cuda"), default="cuda",
                        help="sherpa execution provider; both are verified for the pinned export")
    parser.add_argument("--vad", choices=("silero", "none"), default="silero")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--max-chunk-seconds", type=float, default=20.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        try:
            source = Path(args.input).expanduser().resolve()
            output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else source.parent
            cache_root = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else output_dir / ".transcription-cache"
            RunLogger(cache_root / "run.log").emit("run_interrupted")
        except OSError:
            pass
        print("전사가 중단되었습니다. 같은 요청으로 재실행하면 완료된 청크부터 이어집니다.", file=sys.stderr)
        return 130
    except Exception as exc:
        try:
            source = Path(args.input).expanduser().resolve()
            output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else source.parent
            cache_root = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else output_dir / ".transcription-cache"
            RunLogger(cache_root / "run.log").emit("run_failed", error_type=type(exc).__name__, error=str(exc))
        except OSError:
            pass
        print(f"전사 실패: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
