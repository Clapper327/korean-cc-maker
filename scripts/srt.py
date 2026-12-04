"""Strict SRT I/O and conservative, word-boundary subtitle splitting.

All times are absolute milliseconds in the source media.  Splitting a cue
returns new immutable ``Cue`` objects; callers can keep the raw cues intact.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import os
import re
import tempfile
from typing import Iterable, Sequence


_TIME = re.compile(r"^(\d{2,}):(\d{2}):(\d{2}),(\d{3})$")
_TIMING = re.compile(
    r"^(\d{2,}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(\d{2,}:\d{2}:\d{2},\d{3})$"
)


@dataclass(frozen=True, slots=True)
class Cue:
    index: int
    start_ms: int
    end_ms: int
    text: str


class SRTValidationError(ValueError):
    """Raised when an SRT file cannot be parsed or contains invalid cues."""

    def __init__(self, issues: Sequence[str]) -> None:
        self.issues = tuple(issues)
        super().__init__("Invalid SRT: " + "; ".join(self.issues))


def format_timestamp(milliseconds: int) -> str:
    """Render a nonnegative absolute time as SRT HH:MM:SS,mmm."""
    if not isinstance(milliseconds, int) or milliseconds < 0:
        raise ValueError("SRT time must be a nonnegative integer in milliseconds")
    hours, rest = divmod(milliseconds, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def parse_timestamp(value: str) -> int:
    match = _TIME.fullmatch(value)
    if match is None:
        raise ValueError(f"Invalid SRT timestamp: {value!r}")
    hours, minutes, seconds, millis = map(int, match.groups())
    if minutes > 59 or seconds > 59:
        raise ValueError(f"Invalid SRT timestamp: {value!r}")
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def validate_cues(
    cues: Iterable[Cue],
    *,
    max_chars: int | None = 200,
    max_overlap_ms: int = 0,
    single_line: bool = False,
) -> list[str]:
    """Return diagnostics for numbering, timing, overlap, empty and long cues.

    ``max_chars=None`` disables the length diagnostic.  A length diagnostic is
    useful for review, but is not a reason to discard an otherwise valid raw
    transcript before the natural-splitting pass. Use ``single_line=True`` for
    final captions with one text line per cue.
    """
    if max_overlap_ms < 0:
        raise ValueError("max_overlap_ms must be nonnegative")
    if max_chars is not None and max_chars < 1:
        raise ValueError("max_chars must be positive or None")

    issues: list[str] = []
    previous: Cue | None = None
    for expected_index, cue in enumerate(cues, start=1):
        if cue.index != expected_index:
            issues.append(f"cue {expected_index}: expected index {expected_index}, got {cue.index}")
        if not isinstance(cue.start_ms, int) or not isinstance(cue.end_ms, int):
            issues.append(f"cue {expected_index}: timestamps must be integer milliseconds")
            previous = cue
            continue
        if cue.start_ms < 0:
            issues.append(f"cue {expected_index}: negative start timestamp")
        if cue.end_ms <= cue.start_ms:
            issues.append(f"cue {expected_index}: zero or reversed duration")
        if previous is not None and isinstance(previous.end_ms, int):
            if cue.start_ms < previous.end_ms - max_overlap_ms:
                issues.append(f"cue {expected_index}: overlaps cue {expected_index - 1}")
        if not isinstance(cue.text, str) or not cue.text.strip():
            issues.append(f"cue {expected_index}: empty text")
        else:
            normalized_text = cue.text.replace("\r\n", "\n").replace("\r", "\n")
            if re.search(r"\n[ \t]*\n", normalized_text):
                issues.append(f"cue {expected_index}: blank line inside cue text")
            if single_line and cue.text.splitlines() != [cue.text]:
                issues.append(f"cue {expected_index}: subtitle text must be a single line")
            if max_chars is not None:
                count = len(re.sub(r"\s", "", cue.text))
                if count > max_chars:
                    issues.append(f"cue {expected_index}: unusually long text ({count} > {max_chars} characters)")
        previous = cue
    return issues


def parse_srt(content: str, *, max_chars: int | None = None) -> list[Cue]:
    """Parse an SRT string, rejecting malformed blocks and invalid timing."""
    content = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not content:
        return []
    cues: list[Cue] = []
    for block_number, block in enumerate(re.split(r"\n\s*\n", content), start=1):
        lines = block.split("\n")
        if len(lines) < 3:
            raise SRTValidationError([f"block {block_number}: missing index, timing, or text"])
        if not lines[0].isdigit():
            raise SRTValidationError([f"block {block_number}: invalid index {lines[0]!r}"])
        timing = _TIMING.fullmatch(lines[1].strip())
        if timing is None:
            raise SRTValidationError([f"block {block_number}: invalid timing line {lines[1]!r}"])
        try:
            start_ms = parse_timestamp(timing.group(1))
            end_ms = parse_timestamp(timing.group(2))
        except ValueError as exc:
            raise SRTValidationError([f"block {block_number}: {exc}"]) from exc
        cues.append(Cue(int(lines[0]), start_ms, end_ms, "\n".join(lines[2:]).strip()))
    issues = validate_cues(cues, max_chars=max_chars)
    if issues:
        raise SRTValidationError(issues)
    return cues


def read_srt(path: str | Path, *, max_chars: int | None = None) -> list[Cue]:
    return parse_srt(Path(path).read_text(encoding="utf-8-sig"), max_chars=max_chars)


def _srt_text_lines(value: str) -> str:
    return value.strip().replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")


def render_srt(cues: Iterable[Cue], *, max_chars: int | None = None) -> str:
    """Serialize valid cues with CRLF line endings, including a final newline."""
    cue_list = list(cues)
    issues = validate_cues(cue_list, max_chars=max_chars)
    if issues:
        raise SRTValidationError(issues)
    blocks = [
        f"{cue.index}\r\n{format_timestamp(cue.start_ms)} --> "
        f"{format_timestamp(cue.end_ms)}\r\n{_srt_text_lines(cue.text)}"
        for cue in cue_list
    ]
    return "\r\n\r\n".join(blocks) + ("\r\n" if blocks else "")


def write_srt(cues: Iterable[Cue], path: str | Path, *, max_chars: int | None = None) -> Path:
    """Validate and atomically write UTF-8 SRT; never leave a partial file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    body = render_srt(cues, max_chars=max_chars)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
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


def renumber_cues(cues: Iterable[Cue]) -> list[Cue]:
    return [replace(cue, index=index) for index, cue in enumerate(cues, start=1)]


def _boundary_bonus(word: str) -> float:
    if word.endswith((".", "?", "!", "。", "？", "！")):
        return 0.45
    bare = re.sub(r"[,，;:]+$", "", word)
    if word.endswith((",", "，", ";", ":")):
        return 0.18
    if bare.endswith(("지만", "는데", "으면", "해서", "하고", "있고", "이며", "니까", "때문에")):
        return 0.25
    return 0.0


def _boundary_penalty(left: str, right: str) -> float:
    """Discourage cuts that leave a grammatical dependent on either side."""
    left_core = re.sub(r"[,.;:!?，。；：！？]+$", "", left)
    right_start = re.sub(r"^[,.;:!?，。；：！？]+", "", right)
    left_word = left_core.split()[-1] if left_core.split() else ""
    if left_core.endswith("있는데") and right_start.startswith("이제"):
        # Keep the user-approved clip boundary before a clearly new topic clause.
        return 0.0
    if left_core.endswith("라고") and right_start.startswith("할"):
        return 2.2
    if len(left_core) >= 2 and right.startswith(left_core):
        # Keep a false start and its immediate restart in one caption; a
        # punctuation mark after the abandoned form is not a clause boundary.
        return 0.85
    if left_core.endswith(("보지", "하지", "가지", "먹지", "듣지", "알지", "쓰지", "느끼지")) and right.startswith(("못", "않", "말")):
        # Keep Korean -지 negation together with its auxiliary predicate.
        return 3.0
    if left_core.endswith((
        "면서", "아서", "어서", "해서", "해가지고", "하려고", "하다가", "느라고",
        "니까", "므로", "가서", "가셔서", "받아서", "이어받아서", "이어가지고", "가지고",
        "지만", "는데", "은데", "으면", "면", "해도", "하니", "하니까", "성공적으로",
        "이란", "라는", "이라는", "란", "인", "적인", "하는", "한", "된", "될",
        "있는", "없는", "게끔", "것으로", "도록", "던", "했던", "하셨던", "거라",
    )):
        # These endings lead into a dependent clause or an unfinished action.
        return 2.2
    if left_core.endswith((
        "은", "는", "이", "가", "을", "를", "에", "에서", "으로", "로", "와", "과",
        "도", "만", "의", "에게", "한테", "께", "처럼", "까지", "부터", "보다",
    )):
        # A Korean particle normally needs the word or predicate that follows it.
        return 3.0
    if left_word in {"그", "이", "저", "가장", "처음", "야"}:
        return 1.8
    if left_word.endswith("히"):
        return 1.8
    if left_word in {"사"} and right_start.startswith(("온다", "오는", "왔다")):
        return 2.2
    if left_word == "세" and right_start.startswith("살"):
        return 2.2
    if left_word.endswith("해야") and right_start.startswith(("되면", "할")):
        return 2.2
    if left_word in {"할", "될", "있을", "없을", "높일", "필요할"} and right_start.startswith(("수", "것인가", "텐데")):
        return 3.0
    if left_word.endswith("이렇게") and right_start.startswith(("해가지고", "해서", "만들어서")):
        return 2.2
    if left_word.endswith("처음") and right_start.startswith(("지은", "만든", "만들")):
        return 2.2
    if left_word.endswith("라고") and right_start.startswith(("하셨", "한", "말씀")):
        return 2.2
    if left_word == "말씀드린" and right_start.startswith(("문제", "내용")):
        return 2.2
    if left_word == "에너지" and right_start.startswith("문제"):
        return 2.2
    if left_word == "딱" and right_start.startswith(("눌렀", "떴", "등장")):
        return 2.2
    if left_word.endswith("고") and right_start.startswith(("있기", "있는")):
        return 2.2
    if left_word == "수" and right_start.startswith(("있게끔", "있을", "있도록")):
        return 2.5
    if left_word == "보통은" and right_start.startswith("장치"):
        return 2.2
    if left_word.endswith(("넣느냐", "동시에")) and right_start.startswith(("1,", "1.")):
        return 1.5
    if left_word.endswith("해서") and right_start.startswith(("아", "네,")):
        return 0.0
    if left_word.endswith("하고") and right_start.startswith(("있고", "저도", "이제", "또", "그")):
        return 1.85
    if left_word.endswith("라") and right_start.startswith("그러는데"):
        return 1.85
    if right_start.startswith(("교수님", "박사님", "선생님", "원장님")) and re.search(r"[가-힣]{2,}$", left_word):
        return 2.2
    if left_core in {"그리고", "그래서", "그런데", "근데", "그러면", "아니면", "또", "음", "뭐", "이런", "그런", "저런", "항상", "전", "아", "그", "밤", "아침"}:
        return 1.5
    if left_core.endswith("당시만") and right_start.startswith("해도"):
        return 1.5
    if (left_core, right) in {
        ("두", "가지가"),
        ("주도적인", "역할을"),
        ("중추적인", "역할을"),
        ("의미도", "없는"),
        ("받고", "있는"),
        ("이끌어", "가는"),
        ("거기에", "대한"),
        ("오랫동안", "그"),
        ("라고", "하면"),
        ("라고", "하는"),
        ("이렇게", "해가지고"),
        ("이렇게", "키우는"),
        ("전", "세계적인"),
    }:
        return 2.6
    if left_core.endswith(("에서", "에")) and right_start.startswith(("바라봤을", "부임했", "가셔서", "있을", "뭐", "그 계보")):
        return 1.85
    if (left_core, right) in {
        ("데", "다니면서"),
        ("건", "뭐였냐면"),
        ("최첨단", "장치인"),
        ("이런", "연구를"),
        ("실험하고", "저도"),
        ("한꺼번에", "할래"),
        ("잘", "일어날"),
        ("저희", "제자들이"),
    }:
        return 2.6
    if left_core.endswith("에서") and right_start.startswith(("또", "주도적인")):
        return 1.85
    if left_core.endswith("하고") and right_start.startswith(("저도", "이제", "또", "그")):
        return 1.85
    if left_core.endswith("씩") and right.startswith(("넣자", "넣고", "넣을")):
        return 1.85
    if left_core.endswith(("이제", "지금")) and right_start.startswith(("그", "거기에", "처음")):
        return 1.85
    if left_core.endswith("만") and right_start.startswith(("하셨을", "했을", "하는", "해도")):
        return 2.5
    if left_core.endswith(("라고", "라며")) and right_start.startswith(("하면", "그러")):
        return 1.85
    if left_core.endswith(("하면", "되면", "있으면", "없으면")):
        return 1.75
    if left_core in {"보면", "봤을", "때도", "뭐라", "그 당시만"}:
        return 1.3
    if left_core == "걸" and right.startswith("바탕으로"):
        return 1.4
    if left_core.endswith("시게") and right.startswith("되셨"):
        return 1.85
    if left_core.endswith("시에") and right in {"퇴근하니", "출근해서"}:
        return 1.3
    if right_start.startswith("10시에") and left_word in {"밤", "아침"}:
        return 1.3
    if right.startswith(("이런", "그런", "저런")):
        return 0.85
    if left_core.endswith(("에", "에서", "으로", "로", "에게", "한테")) and right.startswith(
        ("대한", "관한", "위한", "있는", "있었", "가서", "가셔서", "유학을", "돌아와", "부임했", "바라봤을")
    ):
        return 1.85
    if left_core.endswith(("적인", "되신", "만든", "만드는", "하는", "되는", "있는", "없는", "많은", "높은", "낮은", "큰", "작은", "하신", "하셨던", "했던", "가진")):
        return 1.85
    if left_core.endswith("라고") and right in {"하면", "하는", "그럼"}:
        return 1.85
    if left_core.endswith("하고") and right.startswith("있"):
        return 1.85
    if left_core.endswith("하고") and right == "수행" :
        return 1.85
    if left_core.endswith(("시에", "시") ) and right in {"퇴근하니", "출근해서"}:
        return 1.5
    if left_core == "이렇게" and right.startswith(("해가지고", "키우", "말씀드")):
        return 1.85
    if left_core.endswith("하고") and right.startswith("연구"):
        return 1.5
    if right == "수" and left:
        final = left[-1]
        if "\uac00" <= final <= "\ud7a3" and (ord(final) - 0xAC00) % 28 == 8:
            # Keep an adnominal verb ending (e.g. "낼") attached to "수".
            return 1.5
    if right.startswith("것") and left:
        final = left[-1]
        if "\uac00" <= final <= "\ud7a3" and (ord(final) - 0xAC00) % 28 == 8:
            return 1.15
    if left.endswith(("을", "를")) and right in {"할", "될", "낼", "받을", "사용할"}:
        return 1.5
    if left in {
        "수", "수가", "수는", "수도", "것", "것이", "것을", "것은", "것도",
        "뿐만", "굉장히", "상당히", "매우", "너무", "많이", "조금", "좀",
    }:
        return 1.5
    if left.endswith(("돼야", "해야", "되어야", "있어야", "없어야")) and right.startswith(("된", "합", "할")):
        return 1.5
    if left.endswith(("한", "하는", "되는", "있는", "없는", "많은", "새로운", "높은", "낮은", "큰", "작은")):
        return 1.5
    if left.endswith(("이", "가", "은", "는", "을", "를", "의")):
        return 0.30
    if left == "데이터" and right == "센터":
        return 1.2
    if re.fullmatch(r"\d+(?:에서|으로|까지)", left) and re.fullmatch(r"\d+", right):
        return 0.8
    return 0.0


def _natural_groups(text: str, target_chars: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if target_chars < 1:
        raise ValueError("target_chars must be positive")
    # Subtitle size is advisory. Permit a natural clause to run modestly past
    # the target, while keeping explicit short targets from ballooning.
    if target_chars < 30:
        max_suggested = target_chars + 5
    else:
        # With the default target, prefer one intact short sentence to an
        # arbitrary mid-clause cut. Longer sentences are still split around
        # natural clause boundaries below.
        max_suggested = max(target_chars + 40, round(target_chars * 2.3))
    # Search through the full advisory allowance so the splitter can choose a
    # complete clause after a dependent ending instead of cutting at the target.
    candidate_limit = max_suggested
    groups: list[str] = []
    start = 0
    while start < len(words):
        remaining = " ".join(words[start:])
        # Keep a short intact sentence whole, but continue searching after a
        # prior split when the remaining text still contains another clause.
        preserve_limit = max(50, target_chars)
        internal_sentence_end = re.search(r"[.!?。！？].+\S", remaining) is not None
        if (len(remaining) <= preserve_limit and not internal_sentence_end) or start == len(words) - 1:
            groups.append(remaining)
            break
        candidates: list[tuple[float, int]] = []
        lower = max(1, round(target_chars * 0.60))
        upper = candidate_limit
        for boundary in range(start + 1, len(words)):
            left = " ".join(words[start:boundary])
            length = len(left)
            if length > upper and candidates:
                break
            if length < lower or length > upper:
                continue
            right_length = len(" ".join(words[boundary:]))
            score = abs(length - target_chars) / target_chars
            score -= _boundary_bonus(words[boundary - 1])
            score += _boundary_penalty(words[boundary - 1], words[boundary])
            if right_length < max(5, round(target_chars * 0.42)):
                score += 1.0
            candidates.append((score, boundary))
        if candidates:
            boundary = min(candidates)[1]
        else:
            # A single long word may exceed the suggested limit; keep it whole.
            boundary = start + 1
            for probe in range(start + 1, len(words)):
                if len(" ".join(words[start:probe + 1])) > target_chars:
                    break
                boundary = probe + 1
            boundary = min(boundary, len(words) - 1)
        groups.append(" ".join(words[start:boundary]))
        start = boundary
    if len(groups) > 1 and len(groups[-1]) < max(10, round(target_chars * 0.42)):
        combined = groups[-2] + " " + groups[-1]
        if len(combined) <= max_suggested:
            groups[-2:] = [combined]
    return groups


def split_cue(
    cue: Cue,
    target_chars: int,
    *,
    pause_points_ms: Sequence[int] | None = None,
    minimum_duration_ms: int = 100,
) -> list[Cue]:
    """Split near a suggested length at whole-word, natural-language boundaries.

    Optional pause points are *absolute* source-media times.  A pause replaces
    a proportional text-length boundary only when it is near that boundary.
    When timing is too short for all pieces, the original cue is returned.
    """
    if cue.end_ms <= cue.start_ms:
        raise ValueError("cannot split a cue with zero or reversed duration")
    if target_chars < 1 or minimum_duration_ms < 1:
        raise ValueError("target_chars and minimum_duration_ms must be positive")
    groups = _natural_groups(cue.text, target_chars)
    if len(groups) <= 1 or cue.end_ms - cue.start_ms < len(groups) * minimum_duration_ms:
        return [cue]

    weights = [max(1, len(re.sub(r"\s", "", group))) for group in groups]
    total_weight = sum(weights)
    duration = cue.end_ms - cue.start_ms
    usable_pauses = sorted(
        {point for point in (pause_points_ms or ()) if cue.start_ms < point < cue.end_ms}
    )
    tolerance_ms = max(250, min(1000, round(duration * 0.12)))
    boundaries = [cue.start_ms]
    cumulative_weight = 0
    for position, weight in enumerate(weights[:-1], start=1):
        cumulative_weight += weight
        expected = cue.start_ms + round(duration * cumulative_weight / total_weight)
        earliest = boundaries[-1] + minimum_duration_ms
        latest = cue.end_ms - (len(groups) - position) * minimum_duration_ms
        nearby = [
            pause for pause in usable_pauses
            if earliest <= pause <= latest and abs(pause - expected) <= tolerance_ms
        ]
        boundary = min(nearby, key=lambda point: abs(point - expected)) if nearby else expected
        boundaries.append(max(earliest, min(latest, boundary)))
    boundaries.append(cue.end_ms)
    return [
        Cue(cue.index + position, boundaries[position], boundaries[position + 1], group)
        for position, group in enumerate(groups)
    ]


def split_cues(
    cues: Iterable[Cue], target_chars: int, *,
    pause_points_by_index: dict[int, Sequence[int]] | None = None,
    minimum_duration_ms: int = 100,
) -> list[Cue]:
    """Split a full subtitle sequence and assign contiguous SRT indices."""
    split: list[Cue] = []
    for cue in cues:
        pauses = (pause_points_by_index or {}).get(cue.index)
        split.extend(split_cue(
            cue, target_chars, pause_points_ms=pauses,
            minimum_duration_ms=minimum_duration_ms,
        ))
    result = renumber_cues(split)
    issues = validate_cues(result, max_chars=None)
    if issues:
        raise SRTValidationError(issues)
    return result


_SENTENCE_ENDINGS = frozenset(".!?。？！")
_SENTENCE_CLOSERS = frozenset('”’\"\'」』）)]}')


def assemble_sentence_cues(cues: Iterable[Cue]) -> list[Cue]:
    """Join chunk text first, then emit one timed cue per complete sentence.

    Raw ASR/VAD cue boundaries are processing boundaries, not sentence
    boundaries. Text is therefore concatenated across cues before punctuation
    is considered. Sentence times are estimated from character position within
    the contributing raw cue intervals; a sentence spanning chunks spans the
    corresponding absolute media intervals. Exact word timing is not implied.
    """
    raw = list(cues)
    if not raw:
        return []
    issues = validate_cues(raw, max_chars=None)
    if issues:
        raise SRTValidationError(issues)

    characters: list[str] = []
    spans: list[tuple[int, int] | None] = []
    previous_end: int | None = None
    for cue in raw:
        text = re.sub(r"\s+", " ", cue.text.strip())
        if not text:
            continue
        if characters:
            characters.append(" ")
            spans.append((previous_end or cue.start_ms, cue.start_ms))
        duration = cue.end_ms - cue.start_ms
        text_length = len(text)
        for position, character in enumerate(text):
            start = cue.start_ms + round(duration * position / text_length)
            end = cue.start_ms + round(duration * (position + 1) / text_length)
            characters.append(character)
            spans.append((start, end))
        previous_end = cue.end_ms

    joined = "".join(characters)
    if not joined.strip():
        return []

    ranges: list[tuple[int, int]] = []
    sentence_start = 0
    position = 0
    while position < len(joined):
        character = joined[position]
        is_decimal_point = (
            character == "." and position > 0 and position + 1 < len(joined)
            and joined[position - 1].isdigit() and joined[position + 1].isdigit()
        )
        if character not in _SENTENCE_ENDINGS or is_decimal_point:
            position += 1
            continue
        end = position + 1
        while end < len(joined) and joined[end] in _SENTENCE_ENDINGS:
            end += 1
        while end < len(joined) and joined[end] in _SENTENCE_CLOSERS:
            end += 1
        if joined[sentence_start:end].strip():
            ranges.append((sentence_start, end))
        sentence_start = end
        position = end
    if joined[sentence_start:].strip():
        ranges.append((sentence_start, len(joined)))

    result: list[Cue] = []
    previous_cue_end = 0
    for start, end in ranges:
        while start < end and joined[start].isspace():
            start += 1
        while end > start and joined[end - 1].isspace():
            end -= 1
        if start >= end:
            continue
        start_span = spans[start]
        end_span = spans[end - 1]
        assert start_span is not None and end_span is not None
        cue_start = max(start_span[0], previous_cue_end)
        cue_end = max(end_span[1], cue_start + 1)
        sentence = joined[start:end]
        result.append(Cue(len(result) + 1, cue_start, cue_end, sentence))
        previous_cue_end = cue_end

    issues = validate_cues(result, max_chars=None)
    if issues:
        raise SRTValidationError(issues)
    return result
