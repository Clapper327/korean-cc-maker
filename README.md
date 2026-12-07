# Korean CC Maker

오디오·영상을 Codex 채팅에 첨부하고 `이 파일 전사해줘.`라고 요청하면 Codex가 로컬 ASR을 실행하고 raw SRT를 보수적으로 교정해 final SRT를 돌려주는 Codex Skill이다. 별도 GUI, 사용자 입력용 CLI, 단어장 파일은 없다.

```text
미디어 → FFmpeg 16 kHz 모노 WAV → Silero VAD → 독립 청크
      → TeamUNIVA KO beta (native 또는 sherpa-onnx) + ASR 단어장 → raw SRT
      → 현재 Codex의 문맥 교정 → final SRT
```

예시 요청:

- `이 파일 전사해줘.`
- `이 파일 전사해줘. 단어장: 열전소자, 방열판`
- `전사해줘. 단어장: 실험 장치, 온도 센서` 다음 줄에 `자막 길이: 25자`

Codex가 로컬 파일 경로와 필요한 자막 옵션을 내부 스크립트에 넘긴다. 채팅에서 기본으로 전달하는 파일은 `원본파일명.final.srt` 한 개다. raw SRT·텍스트·메타데이터는 별도 내부 작업 폴더에서 검수에 사용한다.

## 개인 Skill 설치와 첫 사용

Skill 폴더 전체(`SKILL.md`, `agents/`, `scripts/`, `assets/`, `references/`, `README.md`)를 `CODEX_HOME/skills/korean-cc-maker`에 둔다. `CODEX_HOME`이 없다면 Windows에서는 `%USERPROFILE%\.codex\skills\korean-cc-maker`이 개인 설치 위치다. 설치 후 파일을 지정하고 채팅에서 `$korean-cc-maker`로 전사를 요청한다. 첨부의 로컬 경로가 Codex에 보이지 않거나 여러 파일 중 대상이 불명확하면 Codex가 그 부분만 확인한다.

아래 준비는 Codex가 수행한다. Python 환경을 준비한 뒤 같은 인터프리터에서 `scripts/doctor.py`, 전사, 교정 스크립트를 실행한다. `doctor.py`는 설치 상태를 점검한다.

1. [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 OS, Python, GPU 드라이버에 맞는 보안 패치가 적용된 최신 안정 버전을 선택한다. CUDA를 사용하려면 NVIDIA GPU와 호환 드라이버가 필요하다. 알려진 취약점이 있는 PyTorch 2.5.1을 새로 설치하거나 그 버전으로 되돌리지 않는다.
2. 같은 로컬 가상환경에 [Qwen3-ASR 공식 패키지](https://github.com/QwenLM/Qwen3-ASR#environment-setup) `qwen-asr==0.0.6`과 `silero-vad==6.2.3`을 설치한다. Qwen ASR 패키지가 자체적으로 고정한 Transformers 등 의존성을 따른다.
3. [FFmpeg 공식 배포 안내](https://ffmpeg.org/download.html)에서 설치한 FFmpeg와 ffprobe를 PATH에 연결한다. `doctor.py`를 다시 실행한 뒤 이용자가 사용하도록 지정한 짧은 로컬 WAV로 모델 로드와 전사를 확인한다. 배포본에는 예제 음성이 없다.

기본 모델은 **TeamUNIVA/qwen3_asr_1.7b_ko_beta**의 고정 revision `442133c30046bb2040ec153bf0bff6f30c3cf71e`다. 첫 사용 시 약 4.7GB의 가중치를 내려받아 로컬 캐시에 둔다. 검증용 forced alignment도 고정 revision의 로컬 모델을 사용한다. 배포 패키지의 설치 조합은 각 PC에서 확인해야 한다.

원본 오디오·영상의 ASR은 로컬에서 실행한다. Codex가 자막을 교정할 때 전사 텍스트를 읽으므로 민감한 자료에는 사용 중인 Codex 환경의 데이터 처리 설정을 확인한다. 원본 업로드를 피하려면 Codex가 읽을 수 있는 로컬 파일 경로를 지정한다. 중간 전사, 입력 경로와 단어장이 포함될 수 있는 로그·캐시는 공유 저장소나 동기화 폴더에 두지 않는다.

## 단어장과 선택형 sherpa-onnx

native Qwen은 단어장을 `context` 입력에, sherpa-onnx Qwen은 recognizer의 `hotwords`에 전달한다. 둘 다 발화를 인식할 때 용어를 참고하며, 최종 텍스트는 원음과 문맥으로 확인한다.

사용자가 sherpa-onnx를 지정한 경우 `scripts/run_sherpa.py`를 호출한다. [공식 sherpa-onnx 런타임](https://k2-fsa.github.io/sherpa/onnx/python/install.html)과 검증된 KO beta ONNX 파일이 이미 준비된 환경에서 사용한다. 모델은 스킬의 `models/sherpa-ko-beta`에 두거나 `--sherpa-model-dir`로 지정한다. 모델 파일과 토크나이저는 `assets/sherpa_ko_beta_manifest.json`의 SHA-256과 일치해야 한다. 배포본은 외부 변환기를 설치하거나 실행하지 않는다.

## 구조와 복구

`scripts/audio.py`는 FFmpeg로 원본과 별개인 WAV를 만든다. `scripts/vad.py`는 512 샘플 스트리밍 Silero VAD로 절대시간 발화를 찾고 20초 이하 청크로 나눈다. `scripts/asr_backend.py`는 native Qwen을 한 번 로드해 청크를 독립 전사한다. `scripts/cache.py`는 입력 fingerprint, 모델 revision, backend, 단어장, 청크 시간과 PCM 해시로 결과를 분리한다. 청크마다 원자적으로 저장하며 재실행 시 이미 끝난 청크를 건너뛴다. CUDA OOM에는 청크를 최대 두 단계 더 나누어 재시도한다. 같은 오류가 계속되면 해당 청크와 원인을 로그에 남기고 중단한다.

`scripts/transcribe.py`는 raw SRT·텍스트·메타데이터만 만든다. **현재 Codex가** 전체 raw를 문맥 단위로 읽고 보수적으로 검토해야 final이 완성된다. `scripts/review.py`는 raw 해시, 마지막으로 검토한 cue 번호, 실제 수정한 cue만 원자적으로 저장한다. 긴 파일에서는 전체 흐름을 여러 부분으로 훑고 앞뒤 cue 문맥이 보이는 블록을 차례대로 검토한다. 블록을 읽지 않은 채 완료 번호만 올리면 이 workflow의 교정 요구를 충족하지 못한다. 인접 청크 경계에 같은 단어가 반복되면 발화자의 실제 반복인지 ASR 경계 중복인지 확인하고, 중복이 분명한 경우만 제거한다. 중단되면 마지막 완료 블록 다음부터 잇는다. 단어장 변경 등으로 raw가 달라졌다면 이전 검토 파일을 보존하고 새 검토 파일을 쓴다.

`scripts/finalize.py`의 자동 분절 결과는 작업용 초안이다. [자막 분절 기준](references/caption-segmentation.md)을 참고하고 맞장구·추임새 삭제 규칙을 적용한다. 문장이 실제로 종결되면 기본적으로 클립을 나누고, 짧은 완결 문장은 유지한다. 긴 문장은 자연스러운 구·절에서 나누되 `어느 정도`, `네 명`, `평균 속도`, `들어갈 수는 있지만`처럼 결속된 표현 내부는 나누지 않는다. 먼저 raw cue를 넘어 문장 전체를 복원하고 경계를 새로 정한다. 사용자 지정 길이는 권장치이며, 무옵션 요청에 20자를 고정 목표로 주입하지 않는다. 도구 단독 기본값 30자와 자동 길이·문법 점수도 최종 편집 판단을 대신하지 않는다. 글자 수 비율로 만든 시각은 초안이므로 음성 정렬 결과와 대조한다. raw SRT는 보존된다.

문장 다듬기는 전사·오류 교정 뒤의 마지막 언어 편집 단계이며, 품질 기준에서는 중요도 1순위다. “마지막”은 작업 순서를 뜻한다.

Codex는 음성 누락을 재검증하고 사용자가 지정한 추임새를 제거한 뒤 **타임코드 없이 한 줄이 한 클립인 자막 텍스트를 먼저 편집하고 끝까지 읽는다.** 독립된 문장을 한 cue에 붙인 곳은 나누고, 수식 관계·단위·의존 표현·고유명사가 잘못 떨어진 곳은 문맥과 함께 복원한다. 문장 뒤에 떨어진 꼬리말과 독립된 짧은 반응은 역할로 구별한다. 문장 편집이 끝난 문자열 배열을 내부 JSON으로 만들어 `scripts/resegment.py`에 전달한다. 이 도구는 그룹 내부 줄바꿈을 거부하고 입력 초안의 토큰·문장부호·순서를 검사하며 시간을 비례 배분한다. 어휘나 문장부호 수정은 초안에 먼저 반영한다. 생각·상상 등 인용이 필요한 표현에는 작은따옴표를 우선한다. 재분절 뒤 음성 정렬 후보와 대조한다. 삭제한 추임새나 `이제`가 다음 구절을 여는 경우, 그 발화가 시작되는 시점에 뒤 자막을 띄운다. [타이밍 예시](references/audio-verification.md)를 참고하고 모든 클립과 인접 경계를 다시 읽는다. 최종 파일은 `validate_cues(..., single_line=True)`로 번호·시각·겹침·빈 cue·본문 줄바꿈을 검사한다. 사용자는 그룹 JSON이나 명령어를 다루지 않는다.

긴 문장이 청크 중간에서 어색하게 잘렸다면 전체 문맥으로 복구한 뒤 절 경계에 맞춰 다시 나눈다.

로그와 정규화 WAV, VAD 결과, 청크 캐시는 Codex가 지정한 캐시 폴더에 둔다. 같은 원본과 같은 단어장으로 다시 실행하면 ASR 완료 청크는 재사용한다. **단어장을 바꾸면 ASR 캐시는 재사용하지 않는다.**

## 내부 점검

```powershell
python scripts/doctor.py
python -m unittest discover -s tests -p 'test_*.py' -v
```

이 테스트는 자막 재분절, 모의 ASR 파이프라인과 FFmpeg 입력 처리를 확인한다. 실제 모델 전사는 별도로 확인한다.

## 배포 전 확인

이 복사본에는 모델 가중치와 로컬 런타임, 개인 작업 교정본이 포함되지 않는다. 공개 배포 전 스크립트와 동봉 리소스, 외부 모델 및 라이브러리의 라이선스와 재배포 조건을 확인한다.
