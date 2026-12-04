"""Apply only Codex-reviewed cue edits and create the final SRT."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from review import load_review
from srt import assemble_sentence_cues, split_cues, validate_cues, write_srt


def finalize(
    raw_path: str | Path, final_path: str | Path, *,
    review_path: str | Path,
    metadata_path: str | Path | None = None,
    target_chars: int | None = None,
) -> dict[str, object]:
    raw = Path(raw_path).resolve(strict=True)
    destination = Path(final_path).resolve()
    if raw == destination:
        raise ValueError("raw SRT는 수정하지 않습니다. 별도 final SRT 경로를 사용해 주세요.")
    state, cues = load_review(raw, review_path, require_complete=True)
    edits = {int(index): text for index, text in state["edits"].items()}
    reviewed = [replace(cue, text=edits.get(cue.index, cue.text)) for cue in cues]

    metadata = None
    if metadata_path:
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8-sig"))
        if not isinstance(metadata, dict):
            raise ValueError("전사 메타데이터가 올바르지 않습니다.")
    if target_chars is None and metadata:
        target_chars = metadata.get("suggested_subtitle_chars")
    if target_chars is not None:
        if not isinstance(target_chars, int) or not 5 <= target_chars <= 120:
            raise ValueError("자막 길이 권장치는 5~120자 사이여야 합니다.")
    # VAD/ASR cue boundaries are internal processing boundaries. First merge
    # text into complete sentences across those boundaries; then split each
    # sentence into natural subtitle clips. A sentence may span several cues,
    # but each cue must end at a complete thought or clause, not at an arbitrary
    # ASR chunk edge. Subtitle length remains a recommendation, not a hard cap.
    assembled = assemble_sentence_cues(reviewed)
    segment_chars = target_chars or 30
    pauses_by_sentence: dict[int, list[int]] = {}
    for sentence in assembled:
        points: set[int] = set()
        for item in (metadata or {}).get("cues", []):
            if not isinstance(item, dict):
                continue
            if not isinstance(item.get("pause_points_ms"), list):
                continue
            raw_start = int(item.get("start_ms", 0))
            raw_end = int(item.get("end_ms", 0))
            if raw_start < sentence.end_ms and raw_end > sentence.start_ms:
                points.update(
                    point for point in item["pause_points_ms"]
                    if isinstance(point, int) and sentence.start_ms < point < sentence.end_ms
                )
        if points:
            pauses_by_sentence[sentence.index] = sorted(points)
    reviewed = split_cues(assembled, segment_chars, pause_points_by_index=pauses_by_sentence)

    issues = validate_cues(reviewed, max_chars=None)
    if issues:
        raise ValueError("final SRT 검증 실패: " + "; ".join(issues))
    if metadata:
        duration_ms = round(float(metadata["duration_seconds"]) * 1000)
        if reviewed[-1].end_ms > duration_ms + 1:
            raise ValueError("final SRT가 원본 오디오 길이를 벗어났습니다.")
    write_srt(reviewed, destination, max_chars=None)
    return {"final_srt": str(destination), "raw_cues": len(cues), "final_cues": len(reviewed),
            "edited_cues": len(edits), "suggested_length": target_chars,
            "segment_target": segment_chars,
            "caption_policy": "merge ASR chunks, then split into natural clause clips",
            "warnings": issues}


def main() -> int:
    parser = argparse.ArgumentParser(description="Internal Codex conservative SRT finalizer")
    parser.add_argument("raw_srt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--review", required=True, help="Codex-reviewed, raw-hash-bound progress JSON")
    parser.add_argument("--metadata")
    parser.add_argument("--target-chars", type=int)
    args = parser.parse_args()
    try:
        result = finalize(args.raw_srt, args.output, review_path=args.review,
                          metadata_path=args.metadata, target_chars=args.target_chars)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"final SRT 생성 실패: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
