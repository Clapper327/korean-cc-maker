"""Checkpoint Codex's human-language cue review without changing raw SRT."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from srt import Cue, format_timestamp, read_srt


REVIEW_SCHEMA = 1


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                     prefix=f".{path.stem}.", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def init_review(raw_path: str | Path, review_path: str | Path) -> dict[str, Any]:
    raw = Path(raw_path).resolve(strict=True)
    review = Path(review_path)
    cues = read_srt(raw)
    if not cues:
        raise ValueError("raw SRT에 검토할 cue가 없습니다.")
    digest = _hash(raw)
    if review.exists():
        return load_review(raw, review, require_complete=False)[0]
    state = {"schema_version": REVIEW_SCHEMA, "raw_sha256": digest,
             "cue_count": len(cues), "reviewed_through": 0, "edits": {}}
    _atomic_json(review, state)
    return state


def load_review(
    raw_path: str | Path, review_path: str | Path, *, require_complete: bool = True
) -> tuple[dict[str, Any], list[Cue]]:
    raw = Path(raw_path).resolve(strict=True)
    cues = read_srt(raw)
    state = json.loads(Path(review_path).read_text(encoding="utf-8-sig"))
    if not isinstance(state, dict) or state.get("schema_version") != REVIEW_SCHEMA:
        raise ValueError("교정 진행 파일의 schema가 올바르지 않습니다.")
    if state.get("raw_sha256") != _hash(raw) or state.get("cue_count") != len(cues):
        raise ValueError("raw SRT가 교정 시작 후 변경되었습니다. 새 교정 진행 파일을 만드세요.")
    through = state.get("reviewed_through")
    if not isinstance(through, int) or not 0 <= through <= len(cues):
        raise ValueError("검토 완료 cue 번호가 올바르지 않습니다.")
    if require_complete and through != len(cues):
        raise ValueError(f"교정 검토가 미완료입니다: {through}/{len(cues)} cue")
    edits = state.get("edits")
    if not isinstance(edits, dict):
        raise ValueError("교정 cue 목록이 올바르지 않습니다.")
    for key, text in edits.items():
        if not str(key).isdigit() or not 1 <= int(key) <= through or not isinstance(text, str) or not text.strip():
            raise ValueError(f"올바르지 않은 cue 수정: {key!r}")
    return state, cues


def next_block(
    raw_path: str | Path, review_path: str | Path, output_path: str | Path, *,
    block_size: int = 50, context_cues: int = 3,
) -> tuple[int, int]:
    if block_size < 1 or context_cues < 0:
        raise ValueError("block_size는 양수, context_cues는 0 이상이어야 합니다.")
    state, cues = load_review(raw_path, review_path, require_complete=False)
    first = state["reviewed_through"] + 1
    last = min(len(cues), first + block_size - 1)
    if first > len(cues):
        return first, len(cues)
    display_first = max(1, first - context_cues)
    display_last = min(len(cues), last + context_cues)
    lines = [f"검토 대상 cue: {first}–{last} / {len(cues)}", "[문맥] cue는 읽되 다시 기록하지 않습니다.", ""]
    for cue in cues[display_first - 1:display_last]:
        label = "검토" if first <= cue.index <= last else "문맥"
        lines.extend([f"[{label}] {cue.index}  {format_timestamp(cue.start_ms)} --> {format_timestamp(cue.end_ms)}",
                      cue.text, ""])
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return first, last


def update_review(
    raw_path: str | Path, review_path: str | Path, through: int, *,
    block_edits_path: str | Path | None = None,
) -> dict[str, Any]:
    state, cues = load_review(raw_path, review_path, require_complete=False)
    previous = state["reviewed_through"]
    if not previous < through <= len(cues):
        raise ValueError(f"검토 진행 번호는 {previous + 1}부터 {len(cues)} 사이로 증가해야 합니다.")
    block_edits: dict[str, Any] = {}
    if block_edits_path is not None:
        block_edits = json.loads(Path(block_edits_path).read_text(encoding="utf-8-sig"))
        if isinstance(block_edits, dict) and "edits" in block_edits:
            block_edits = block_edits["edits"]
        if not isinstance(block_edits, dict):
            raise ValueError("블록 교정 파일은 cue 번호와 텍스트의 JSON 객체여야 합니다.")
    for key, text in block_edits.items():
        if not str(key).isdigit() or not previous < int(key) <= through:
            raise ValueError(f"cue {key!r}는 이번 검토 블록의 번호가 아닙니다.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"cue {key!r}의 수정 텍스트가 비어 있습니다.")
        state["edits"][str(int(key))] = text.strip()
    state["reviewed_through"] = through
    _atomic_json(Path(review_path), state)
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description="Internal Codex cue-review checkpoint helper")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("raw_srt")
    init.add_argument("--review", required=True)
    block = sub.add_parser("block")
    block.add_argument("raw_srt")
    block.add_argument("--review", required=True)
    block.add_argument("--output", required=True)
    block.add_argument("--count", type=int, default=50)
    block.add_argument("--context", type=int, default=3)
    update = sub.add_parser("update")
    update.add_argument("raw_srt")
    update.add_argument("--review", required=True)
    update.add_argument("--through", type=int, required=True)
    update.add_argument("--block-edits")
    args = parser.parse_args()
    try:
        if args.command == "init":
            state = init_review(args.raw_srt, args.review)
            result = {"review": str(Path(args.review).resolve()), "reviewed_through": state["reviewed_through"],
                      "cue_count": state["cue_count"]}
        elif args.command == "block":
            first, last = next_block(args.raw_srt, args.review, args.output,
                                     block_size=args.count, context_cues=args.context)
            result = {"block_file": str(Path(args.output).resolve()), "first": first, "last": last}
        else:
            state = update_review(args.raw_srt, args.review, args.through, block_edits_path=args.block_edits)
            result = {"reviewed_through": state["reviewed_through"], "cue_count": state["cue_count"],
                      "edited_cues": len(state["edits"])}
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"교정 진행 실패: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
