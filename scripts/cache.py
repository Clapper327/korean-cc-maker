"""Resumable, per-chunk ASR cache bound to input, model and glossary.

Cache entries are data, never executable files.  A different media file,
model revision, backend, glossary or processing option gets a different
namespace.  Writes are atomic so an interrupted transcription cannot leave
a result that appears complete.
"""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
import unicodedata


# Version 1 sorted glossary terms before hashing.  That could reuse a result
# from a differently ordered context prompt; discard those old namespaces.
CACHE_VERSION = 2
_SAMPLE_BYTES = 1024 * 1024


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def input_identity(path: str | Path) -> dict[str, str | int]:
    """Fingerprint source media using path, size, mtime and edge content.

    Reading at most 2 MiB avoids rescanning a multi-hour video during resume.
    The edge digest also distinguishes files with the same metadata in normal
    editing/copy workflows.  It is not a cryptographic full-file attestation.
    """
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Not a regular input file: {source}")
    stat = source.stat()
    digest = sha256()
    with source.open("rb") as handle:
        first = handle.read(_SAMPLE_BYTES)
        digest.update(first)
        if stat.st_size > _SAMPLE_BYTES:
            handle.seek(max(0, stat.st_size - _SAMPLE_BYTES))
            digest.update(handle.read(_SAMPLE_BYTES))
    return {
        "path": str(source),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "edge_sha256": digest.hexdigest(),
    }


def _normalize_glossary(glossary: Sequence[str]) -> list[str]:
    # Order matters: qwen-asr receives the terms in this order as a prompt.
    return list(dict.fromkeys(
        unicodedata.normalize("NFC", word.strip())
        for word in glossary if isinstance(word, str) and word.strip()
    ))


class ChunkCache:
    """A scope-aware cache for independent ASR chunks.

    ``options`` should include every preprocessing/VAD setting that can change
    the audio supplied for a given interval.  A SHA-256 of the actual chunk's
    PCM bytes can additionally be passed as ``audio_sha256`` to load/save.
    ``load`` returns the complete saved record or ``None`` on a miss.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        input_path: str | Path,
        model_id: str,
        backend: str,
        *,
        revision: str | None = None,
        glossary: Sequence[str] = (),
        options: Mapping[str, Any] | None = None,
    ) -> None:
        if not model_id or not backend:
            raise ValueError("model_id and backend are required for cache safety")
        self.input_identity = input_identity(input_path)
        self.scope = {
            "version": CACHE_VERSION,
            "input": self.input_identity,
            "model_id": model_id,
            "revision": revision,
            "backend": backend,
            "glossary": _normalize_glossary(glossary),
            # Normalize JSON-compatible settings so a save/load round trip
            # compares equal even if the caller supplied tuples, for example.
            "options": json.loads(_canonical_bytes(dict(options or {}))),
        }
        self.scope_sha256 = sha256(_canonical_bytes(self.scope)).hexdigest()
        self.directory = Path(cache_dir) / self.scope_sha256
        self.directory.mkdir(parents=True, exist_ok=True)

    def _chunk_descriptor(
        self, start_ms: int, end_ms: int, audio_sha256: str | None
    ) -> dict[str, str | int | None]:
        if not isinstance(start_ms, int) or not isinstance(end_ms, int):
            raise TypeError("chunk timestamps must be integer milliseconds")
        if start_ms < 0 or end_ms <= start_ms:
            raise ValueError("chunk must have a nonnegative start and positive duration")
        if audio_sha256 is not None:
            if len(audio_sha256) != 64 or any(char not in "0123456789abcdef" for char in audio_sha256.lower()):
                raise ValueError("audio_sha256 must be a 64-digit hexadecimal SHA-256 digest")
            audio_sha256 = audio_sha256.lower()
        return {"start_ms": start_ms, "end_ms": end_ms, "audio_sha256": audio_sha256}

    def _entry_path(self, descriptor: Mapping[str, Any]) -> Path:
        digest = sha256(_canonical_bytes({"scope_sha256": self.scope_sha256, "chunk": descriptor})).hexdigest()
        return self.directory / f"{digest}.json"

    def load(
        self, start_ms: int, end_ms: int, *, audio_sha256: str | None = None
    ) -> dict[str, Any] | None:
        """Return a verified cached record or None for a missing/corrupt entry."""
        descriptor = self._chunk_descriptor(start_ms, end_ms, audio_sha256)
        path = self._entry_path(descriptor)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, UnicodeError, json.JSONDecodeError, OSError):
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("version") != CACHE_VERSION:
            return None
        if payload.get("scope_sha256") != self.scope_sha256:
            return None
        if payload.get("scope") != self.scope or payload.get("chunk") != descriptor:
            return None
        if not isinstance(payload.get("text"), str):
            return None
        extra = payload.get("extra")
        if extra is not None and not isinstance(extra, dict):
            return None
        return payload

    def save(
        self,
        start_ms: int,
        end_ms: int,
        text: str,
        *,
        audio_sha256: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Atomically store a completed chunk and return its JSON path."""
        descriptor = self._chunk_descriptor(start_ms, end_ms, audio_sha256)
        if not isinstance(text, str):
            raise TypeError("ASR result text must be a string")
        if extra is not None and not isinstance(extra, Mapping):
            raise TypeError("extra must be a mapping")
        payload = {
            "version": CACHE_VERSION,
            "scope_sha256": self.scope_sha256,
            "scope": self.scope,
            "chunk": descriptor,
            "text": text,
            "extra": dict(extra or {}),
        }
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        destination = self._entry_path(descriptor)
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", dir=self.directory,
                prefix=f".{destination.stem}.", suffix=".tmp", delete=False,
            ) as handle:
                temporary = handle.name
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
        return destination

