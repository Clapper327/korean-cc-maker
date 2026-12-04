"""Parse optional glossary and subtitle length from a Codex chat request."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


_GLOSSARY = re.compile(r"단어장\s*:\s*([^\n]+)", re.IGNORECASE)
_LENGTH = re.compile(r"자막\s*길이\s*:\s*(\d{1,3})\s*자?", re.IGNORECASE)


@dataclass(frozen=True)
class RequestOptions:
    glossary: tuple[str, ...] = ()
    target_chars: int | None = None


def parse_request_text(message: str) -> RequestOptions:
    if not isinstance(message, str):
        raise TypeError("chat request must be text")
    normalized = unicodedata.normalize("NFC", message.replace("\r\n", "\n"))
    words: list[str] = []
    for match in _GLOSSARY.finditer(normalized):
        body = _LENGTH.split(match.group(1), maxsplit=1)[0]
        body = re.split(r"(?=자막\s*길이\s*:)", body, maxsplit=1)[0]
        for raw in re.split(r"[,，、;；]", body):
            word = raw.strip().strip(".。")
            if word and word not in words:
                words.append(word)
    target_match = _LENGTH.search(normalized)
    target = int(target_match.group(1)) if target_match else None
    if target is not None and not 5 <= target <= 120:
        raise ValueError("자막 길이 권장치는 5~120자 사이여야 합니다.")
    return RequestOptions(tuple(words), target)
