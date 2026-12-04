"""Second-pass ASR audit: compare shorter overlapping windows and flag gaps.

This is a review aid, not proof that the ASR captured every spoken word.
Audio and all reports remain local. It never edits the original transcript.
"""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from asr_backend import MODEL_ID, MODEL_REVISION, NativeQwenBackend
from audio import read_wav_segment, wav_info
from cache import input_identity
from srt import Cue, read_srt, validate_cues


def clean(text: str) -> str:
    return ''.join(ch.lower() for ch in text if ch.isalnum())


def join_overlapping(left: str, right: str) -> str:
    """Trim an exact, normalized edge overlap; leave ambiguous text untouched."""
    left_clean = clean(left)
    right_chars = [(i, c.lower()) for i, c in enumerate(right) if c.isalnum()]
    right_clean = ''.join(c for _, c in right_chars)
    for size in range(min(len(left_clean), len(right_clean), 100), 3, -1):
        if left_clean.endswith(right_clean[:size]):
            return left.strip() + ' ' + right[right_chars[size - 1][0] + 1:].strip()
    return left.strip() + ' ' + right.strip()


def compare(base: str, alternative: str) -> dict:
    a, b = clean(base), clean(alternative)
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    changes = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag != 'equal':
            changes.append({'kind': tag, 'original': a[a1:a2], 'recheck': b[b1:b2]})
    extra = sum(len(item['recheck']) for item in changes if item['kind'] in ('insert', 'replace'))
    missing = sum(len(item['original']) for item in changes if item['kind'] in ('delete', 'replace'))
    return {'similarity': round(matcher.ratio(), 3), 'extra_characters': extra,
            'missing_characters': missing, 'differences': changes,
            'needs_review': bool(extra >= 4 or missing >= 4 or matcher.ratio() < .85)}


def compare_seam(base: str, alternative: str) -> dict:
    """The short seam audio is only a substring of two long original cues."""
    a, b = clean(base), clean(alternative)
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    unmatched = len(b) - matched
    return {'matched_recheck_characters': matched, 'unmatched_recheck_characters': unmatched,
            'recheck_coverage': round(matched / max(1, len(b)), 3),
            'needs_review': bool(not b or unmatched >= 3 or matched / len(b) < .85)}


def make_tasks(cues: list[Cue], duration_ms: int) -> list[dict]:
    """Include every original cue and sample untranscribed gaps > 2 seconds."""
    tasks = []
    cursor = 0
    def add_gap(start: int, end: int) -> None:
        if end - start < 2000:
            return
        while start < end:
            stop = min(start + 10000, end)
            tasks.append({'id': f'gap-{start}-{stop}', 'start_ms': start,
                          'end_ms': stop, 'original': None})
            start = stop
    previous = None
    for cue in cues:
        if cue.start_ms < cursor:
            raise ValueError('raw 자막이 겹치거나 시간순이 아닙니다.')
        add_gap(cursor, cue.start_ms)
        if previous is not None:
            seam_id = f'seam-{previous.index}-{cue.index}'
            context = previous.text + ' ' + cue.text
            if cue.start_ms - previous.end_ms <= 8000:
                tasks.append({'id': seam_id,
                              'start_ms': max(previous.start_ms, previous.end_ms - 4000),
                              'end_ms': min(cue.end_ms, cue.start_ms + 4000),
                              'original': context})
            else:
                tasks.extend([
                    {'id': seam_id + '-left', 'start_ms': max(previous.start_ms, previous.end_ms - 4000),
                     'end_ms': min(cue.start_ms, previous.end_ms + 4000), 'original': context},
                    {'id': seam_id + '-right', 'start_ms': max(previous.end_ms, cue.start_ms - 4000),
                     'end_ms': min(cue.end_ms, cue.start_ms + 4000), 'original': context},
                ])
        tasks.append({'id': f'cue-{cue.index}', 'start_ms': cue.start_ms,
                      'end_ms': cue.end_ms, 'original': cue.text})
        cursor = cue.end_ms
        previous = cue
    add_gap(cursor, duration_ms)
    return tasks


def validate_metadata_cues(cues: list[Cue], metadata: dict) -> None:
    recorded = metadata.get('cues')
    if not isinstance(recorded, list) or len(recorded) != len(cues):
        raise ValueError('raw SRT와 메타데이터의 cue 수가 다릅니다.')
    for cue, item in zip(cues, recorded):
        if not isinstance(item, dict) or (item.get('index'), item.get('start_ms'), item.get('end_ms')) != (cue.index, cue.start_ms, cue.end_ms):
            raise ValueError(f'raw SRT와 메타데이터의 시간 또는 번호가 다릅니다: cue {cue.index}')


def run_task(task: dict, wav: Path, backend: NativeQwenBackend, glossary: tuple[str, ...]) -> dict:
    start, end = task['start_ms'] / 1000, task['end_ms'] / 1000
    if task['original'] is None or task['id'].startswith('seam-') or end - start <= 3.0:
        windows = [(start, end)]
    else:
        middle = (start + end) / 2
        windows = [(start, min(end, middle + .6)), (max(start, middle - .6), end)]
    texts = []
    for a, b in windows:
        audio, sr = read_wav_segment(wav, a, b)
        texts.append(backend.transcribe(audio, sr, glossary).text)
    alternative = texts[0] if len(texts) == 1 else join_overlapping(*texts)
    if task['original'] is None:
        comparison = {'needs_review': bool(clean(alternative)), 'reason': 'untranscribed_gap'}
    elif task['id'].startswith('seam-'):
        comparison = compare_seam(task['original'], alternative)
    else:
        comparison = compare(task['original'], alternative)
    return {**task, 'windows': [[round(a, 3), round(b, 3)] for a, b in windows],
            'window_texts': texts, 'alternative': alternative, 'comparison': comparison}


def save_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix='.verify-', suffix='.tmp', delete=False) as f:
            temporary = f.name
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and Path(temporary).exists():
            Path(temporary).unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description='Local second-pass ASR omission audit')
    parser.add_argument('raw_srt'); parser.add_argument('--wav', required=True)
    parser.add_argument('--metadata', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=['cuda:0', 'cpu'], default='cuda:0')
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument('--sample-cue', type=int, help='diagnostic single-cue run; never marks audit complete')
    sample.add_argument('--sample-seam', type=int, help='diagnose the seam after the given cue')
    args = parser.parse_args()
    raw = Path(args.raw_srt).resolve(strict=True)
    wav = Path(args.wav).resolve(strict=True)
    meta = Path(args.metadata).resolve(strict=True)
    output = Path(args.output).resolve()
    if output in (raw, wav, meta):
        raise ValueError('검증 보고서는 입력 파일과 다른 경로에 저장해야 합니다.')
    metadata = json.loads(meta.read_text(encoding='utf-8-sig'))
    cues = read_srt(raw, max_chars=None)
    problems = validate_cues(cues, max_chars=None)
    if problems: raise ValueError('raw SRT 구조 오류: ' + '; '.join(problems))
    validate_metadata_cues(cues, metadata)
    _, _, duration = wav_info(wav)
    if abs(float(metadata['duration_seconds']) - duration) > .1:
        raise ValueError('WAV와 전사 메타데이터의 길이가 맞지 않습니다.')
    tasks = make_tasks(cues, round(duration * 1000))
    if args.sample_cue is not None:
        tasks = [task for task in tasks if task['id'] == f'cue-{args.sample_cue}']
        if not tasks: raise ValueError('지정한 raw cue가 없습니다.')
    if args.sample_seam is not None:
        tasks = [task for task in tasks if task['id'].startswith(f'seam-{args.sample_seam}-')]
        if not tasks: raise ValueError('지정한 경계가 없습니다.')
    identity = {'raw_sha256': sha256(raw.read_bytes()).hexdigest(),
                'metadata_sha256': sha256(meta.read_bytes()).hexdigest(),
                'wav': input_identity(wav), 'model': MODEL_ID, 'revision': MODEL_REVISION,
                'device': args.device, 'glossary': metadata.get('glossary', []),
                'sample_cue': args.sample_cue, 'sample_seam': args.sample_seam,
                'algorithm': 'two-overlap-seam-v3'}
    if output.exists():
        data = json.loads(output.read_text(encoding='utf-8-sig'))
        if data.get('identity') != identity:
            raise ValueError('기존 보고서가 다른 입력/옵션에 속합니다. 다른 출력 경로를 사용하세요.')
    else:
        data = {'identity': identity, 'total': len(tasks), 'complete': False, 'results': {}}
    backend = NativeQwenBackend(device=args.device)
    for task in tasks:
        if task['id'] in data['results']: continue
        print(f"재검증 {len(data['results']) + 1}/{len(tasks)}: {task['id']}", flush=True)
        data['results'][task['id']] = run_task(task, wav, backend, tuple(identity['glossary']))
        save_atomic(output, data)
    data['complete'] = args.sample_cue is None and args.sample_seam is None and len(data['results']) == len(tasks)
    data['flagged'] = sum(r['comparison']['needs_review'] for r in data['results'].values())
    save_atomic(output, data)
    print(json.dumps({'output': str(output), 'complete': data['complete'],
                      'checked': len(data['results']), 'total': len(tasks),
                      'flagged': data['flagged']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
