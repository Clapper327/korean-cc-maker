"""Locally align reviewed raw speech text to audio, keeping chunk provenance.

This produces candidate word/fragment times, not proof of transcript accuracy
and not a finished SRT. Verify suspect alignments and omissions against audio.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from audio import read_wav_segment, wav_info
from cache import input_identity
from review import load_review
from srt import read_srt, validate_cues
from verify_audio import save_atomic, validate_metadata_cues

ALIGNER_ID = 'Qwen/Qwen3-ForcedAligner-0.6B'
ALIGNER_REVISION = 'c7cbfc2048c462b0d63a45797104fc9db3ad62b7'


def align_task(cue, text, wav, aligner) -> dict:
    samples, sample_rate = read_wav_segment(wav, cue.start_ms / 1000, cue.end_ms / 1000)
    result = aligner.align(audio=(samples, sample_rate), text=text, language='Korean')[0]
    duration = (cue.end_ms - cue.start_ms) / 1000
    items, warnings = [], []
    previous_start = 0.0
    for item in result:
        start, end = float(item.start_time), float(item.end_time)
        if not (0 <= start <= end <= duration + .1) or start < previous_start:
            warnings.append('out_of_range_or_unordered')
        if end <= start:
            warnings.append('zero_duration')
        items.append({'text': item.text, 'start_ms': cue.start_ms + round(start * 1000),
                      'end_ms': cue.start_ms + round(end * 1000)})
        previous_start = start
    if not items:
        warnings.append('no_alignment')
    return {'index': cue.index, 'chunk_start_ms': cue.start_ms, 'chunk_end_ms': cue.end_ms,
            'text': text, 'items': items, 'warnings': sorted(set(warnings))}


def main() -> int:
    p = argparse.ArgumentParser(description='Local reviewed-text/audio timestamp alignment')
    p.add_argument('raw_srt'); p.add_argument('--wav', required=True)
    p.add_argument('--metadata', required=True); p.add_argument('--output', required=True)
    p.add_argument('--review', help='optional completed review.json for corrected raw text')
    p.add_argument('--device', choices=['cuda:0', 'cpu'], default='cuda:0')
    p.add_argument('--sample-cue', type=int)
    args = p.parse_args()
    raw, wav, metadata = (Path(x).resolve(strict=True) for x in (args.raw_srt, args.wav, args.metadata))
    output = Path(args.output).resolve()
    review_path = Path(args.review).resolve(strict=True) if args.review else None
    if output in {raw, wav, metadata, review_path}:
        raise ValueError('정렬 결과는 입력과 다른 파일이어야 합니다.')
    meta = json.loads(metadata.read_text(encoding='utf-8-sig'))
    _, _, duration = wav_info(wav)
    if abs(float(meta['duration_seconds']) - duration) > .1:
        raise ValueError('WAV와 메타데이터 길이가 맞지 않습니다.')
    if review_path:
        state, cues = load_review(raw, review_path, require_complete=True)
        edits = state['edits']
    else:
        cues, edits = read_srt(raw, max_chars=None), {}
    errors = validate_cues(cues, max_chars=None)
    if errors: raise ValueError('; '.join(errors))
    validate_metadata_cues(cues, meta)
    selected = [c for c in cues if args.sample_cue is None or c.index == args.sample_cue]
    if not selected: raise ValueError('지정한 raw cue가 없습니다.')
    identity = {'raw_sha256': sha256(raw.read_bytes()).hexdigest(),
                'metadata_sha256': sha256(metadata.read_bytes()).hexdigest(),
                'review_sha256': sha256(review_path.read_bytes()).hexdigest() if review_path else None,
                'wav': input_identity(wav), 'model': ALIGNER_ID, 'revision': ALIGNER_REVISION,
                'device': args.device, 'sample_cue': args.sample_cue, 'algorithm': 'raw-cue-v1'}
    if output.exists():
        data = json.loads(output.read_text(encoding='utf-8-sig'))
        if data.get('identity') != identity:
            raise ValueError('기존 정렬 결과가 다른 입력/옵션에 속합니다. 다른 출력 경로를 사용하세요.')
    else:
        data = {'identity': identity, 'total': len(selected), 'complete': False, 'results': {}}
    from huggingface_hub import snapshot_download
    from qwen_asr import Qwen3ForcedAligner
    import torch
    snapshot = snapshot_download(ALIGNER_ID, revision=ALIGNER_REVISION, local_files_only=True, token=False)
    aligner = Qwen3ForcedAligner.from_pretrained(
        snapshot, dtype=torch.bfloat16 if args.device.startswith('cuda') else torch.float32,
        device_map=args.device, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    for cue in selected:
        if str(cue.index) in data['results']: continue
        print(f"음성 정렬 {len(data['results']) + 1}/{len(selected)}: cue-{cue.index}", flush=True)
        data['results'][str(cue.index)] = align_task(cue, edits.get(str(cue.index), cue.text), wav, aligner)
        save_atomic(output, data)
    data['complete'] = args.sample_cue is None and len(data['results']) == len(selected)
    data['flagged'] = sum(bool(item['warnings']) for item in data['results'].values())
    save_atomic(output, data)
    print(json.dumps({'output': str(output), 'complete': data['complete'],
                      'checked': len(data['results']), 'total': len(selected),
                      'flagged': data['flagged']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
