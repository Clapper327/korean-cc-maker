"""Rebuild subtitle text groups after Codex reviews semantic boundaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

from srt import Cue, read_srt, renumber_cues, validate_cues, write_srt


def resegment(cues: list[Cue], groups: list[str]) -> list[Cue]:
    """Apply reviewed cue text groups while retaining approximate source time.

    Each group is a single line and must preserve source tokens and order. When a group
    boundary falls inside an input cue, token times are interpolated across
    that cue's existing interval. Joining captions uses the outer source times.
    """
    token_texts: list[str] = []
    token_times: list[tuple[int, int]] = []
    for cue in cues:
        matches = list(re.finditer(r"\S+", cue.text))
        text_length = max(1, len(cue.text))
        duration = cue.end_ms - cue.start_ms
        for match in matches:
            start = cue.start_ms + round(duration * match.start() / text_length)
            end = cue.start_ms + round(duration * match.end() / text_length)
            token_texts.append(match.group())
            token_times.append((start, end))

    if not groups or any(not isinstance(group, str) or not group.strip() for group in groups):
        raise ValueError("groups must be a nonempty list of nonempty strings")
    for index, group in enumerate(groups, start=1):
        if group.splitlines() != [group]:
            raise ValueError(f"group {index}: subtitle text must be a single line")
    grouped_tokens = [token for group in groups for token in group.split()]
    if grouped_tokens != token_texts:
        raise ValueError("resegmentation must preserve every source word, punctuation mark, and order")

    result: list[Cue] = []
    cursor = 0
    for group in groups:
        count = len(group.split())
        start_ms = token_times[cursor][0]
        end_ms = token_times[cursor + count - 1][1]
        if end_ms <= start_ms:
            # A cue split at a sub-millisecond token boundary still needs a
            # positive SRT duration. Move the end by one millisecond if possible.
            end_ms = start_ms + 1
        result.append(Cue(len(result) + 1, start_ms, end_ms, group.strip()))
        cursor += count

    issues = validate_cues(result, max_chars=None, single_line=True)
    if issues:
        raise ValueError("resegmented SRT is invalid: " + "; ".join(issues))
    return renumber_cues(result)


def main() -> int:
    parser = argparse.ArgumentParser(description="Internal semantic SRT resegmentation")
    parser.add_argument("input_srt")
    parser.add_argument("--groups", required=True, help="UTF-8 JSON file containing an ordered list of single-line captions")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        cues = read_srt(args.input_srt, max_chars=None)
        groups = json.loads(Path(args.groups).read_text(encoding="utf-8-sig"))
        if not isinstance(groups, list):
            raise ValueError("groups JSON must be a list")
        result = resegment(cues, groups)
        write_srt(result, args.output, max_chars=None)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"SRT 재분절 실패: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"final_srt": str(Path(args.output).resolve()), "cues": len(result),
                      "warnings": validate_cues(result, max_chars=None)}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
