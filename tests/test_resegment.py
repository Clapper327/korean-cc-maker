from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from resegment import resegment
from srt import Cue, validate_cues


class ResegmentTests(unittest.TestCase):
    def test_resegment_preserves_text_and_interpolates_positive_times(self) -> None:
        source = [Cue(1, 1000, 9000, "앞에서 이어진 문장을 자연스럽게 나누고 다음 설명을 시작합니다.")]
        groups = ["앞에서 이어진 문장을 자연스럽게 나누고", "다음 설명을 시작합니다."]

        result = resegment(source, groups)

        self.assertEqual([cue.text for cue in result], groups)
        self.assertEqual(" ".join(" ".join(cue.text.split()) for cue in result), source[0].text)
        self.assertEqual(result[0].start_ms, source[0].start_ms)
        self.assertEqual(result[-1].end_ms, source[0].end_ms)
        self.assertGreater(result[0].end_ms, result[0].start_ms)
        self.assertGreaterEqual(result[1].start_ms, result[0].end_ms)
        self.assertEqual(validate_cues(result, max_chars=None, single_line=True), [])

    def test_resegment_rejects_newlines_in_caption_groups(self) -> None:
        source = [Cue(1, 0, 2000, "앞에서 이어진 문장입니다")]
        for group in ("앞에서\n이어진 문장입니다", "앞에서\r\n이어진 문장입니다", "앞에서 이어진 문장입니다\n"):
            with self.subTest(group=group):
                with self.assertRaisesRegex(ValueError, "group 1: subtitle text must be a single line"):
                    resegment(source, [group])

    def test_final_validation_flags_legacy_multiline_captions(self) -> None:
        cues = [Cue(1, 0, 2000, "‘이쯤이면 되지 않을까?’라는\n생각이 들었어요")]
        self.assertEqual(validate_cues(cues), [])
        self.assertEqual(validate_cues(cues, single_line=True), ["cue 1: subtitle text must be a single line"])

    def test_resegment_rejects_text_changes_or_reordering(self) -> None:
        source = [Cue(1, 0, 1000, "단어를 그대로 유지합니다.")]
        with self.assertRaisesRegex(ValueError, "preserve every source word"):
            resegment(source, ["단어를 바꾸지 않습니다."])


if __name__ == "__main__":
    unittest.main()
