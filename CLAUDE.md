# Flexible_WSP

daehanwon(원대한, theo)의 연구 repo다. GitHub는 `github.com/DaehanWon/flexible_wsp`(private)이다.

## 지금 따르는 지시: 1.0 (v2)

- **`1.0/directive_v2.md`가 이 연구의 모든 규칙이다**(theo, 2026-12-01). 지금까지의 WSP 지시를 모두 대신한다. 일을 시작할 때마다 다시 읽는다. 줄여 읽지 않고 적힌 대로 한다. 적힌 대로 할 수 없으면 바꾸지 말고 theo에게 한 줄로 알린다.
- 연구 질문: 대상(Gemma 3 4B IT)보다 작은 편집자가 구조화된 쓰기 도구를 쥐고 대상의 가중치를 고쳐 새 행동을 넣을 수 있는가(지시 1절).
- 할 일은 셋뿐이다: 실험을 돌린다, 분석을 계산한다, 대시보드를 실제와 정확히 같게 유지한다(지시 0절).
- **theo가 시키지 않은 문서는 만들지 않는다.** 사람이 읽는 정리는 대시보드 하나다. 실험마다 남기는 것은 지시 12절의 `result.json`과 `1.0/runs/<run_id>/`의 파일뿐이다.
- 타임라인, 실험을 접거나 줄이는 결정은 theo가 한다. 마감은 2026-12-05(토) KST다.
- 새 작업은 `1.0/` 안에서만 한다. 실험 번호는 `1.0_A`, `1.0_B`, …다.
- 0.x 자료는 `archive/0.x/`에 얼려 두었다(얼린 커밋 b8c81e8). 고치지 않는다. 0.x에서 쓴 GPU-시간은 `archive/0.x/cost_final.jsonl`에 있다.
- 코드: 오래 도는 실행은 스크립트로만 돌린다(`1.0/tools/run.py` 래퍼를 거친다). 노트북은 분석에만 쓴다(지시 4.2). 예전의 "노트북만, .py 금지" 규칙은 1.0에서 쓰지 않는다.
- 독립 검토는 1.0_B 본 실행 직전에 한 번만 한다(지시 4.9).

## 시간

- 시간에 관한 말은 모두 KST로 한다. 보고, 기록, 커밋 메시지가 모두 해당한다.
- 서버 시계는 UTC다. 시각은 `TZ=Asia/Seoul date`로 읽은 값만 쓴다. 추측한 시각을 쓰지 않는다.

## 서버와 안전 (지시에 없는 것은 그대로 지킨다)

- **cs103의 GPU1·GPU2·GPU3·GPU4를 쓴다**(theo, 2026-12-01 02:4x). UUID는 `scripts/cs103.sh`에 있다. GPU0, 5·6·7, MIG는 쓰지도, 조회하지도, 말하지도 않는다.
- penguin(GB10)도 쓴다. `scripts/penguin.sh`를 거치고 폴더는 `~/Flexible_WSP` 하나다. 우리 실행 합계 115 GiB, 95°C 열 관문.
- 쓸 수 있는 카드는 cs103 GPU1~4, penguin, MLML 최대 4장이다(theo, 2026-12-01 03:4x).
- MLML(hinton, bengio)은 이 프로젝트가 최대 4장까지 쓴다. **lecun은 쓰지 않는다.** Slurm 배치 job으로만, `scripts/mlml.sh`를 거친다. 폴더는 `/work/daehan/Flexible_WSP`다.
- 접속은 `scripts/cs103.sh`로만 한다. 서버 주소는 `../CREDENTIAL/CANREAD/CS103.md`에서 읽는다. 비밀번호 파일 `../CREDENTIAL/DONOTREAD/*`는 `sshpass -f`로 넘기기만 한다. 읽지도, 출력하지도, 보내지도 않는다.
- 서버의 프로젝트 폴더는 `/data/daehan/Flexible_WSP` 하나다. 공유하는 것은 모델 캐시 `HF_HOME=/data/daehan/hf_home` 하나다.
- 우리 프로세스의 메모리는 프로세스 안에서 잰다(`torch.cuda.max_memory_allocated()`). `scripts/cs103.sh`는 프로세스 목록 조회와 `--query-compute-apps`를 막는다(theo의 예전 지시). 카드에 올릴지는 `memory.free`로 정한다(지시 4.3).
- 이 프로젝트가 띄우지 않은 프로세스는 끝내지 않는다. 프로세스는 PID로만 끝낸다. sudo, systemctl, pkill, killall은 쓰지 않는다.
- 다른 프로젝트(Square_Attention, toy-neo, ComplexiT_WoT)의 파일, 프로세스, 자동화를 건드리지 않는다.
- 로컬 Mac에서는 모델 코드를 돌리지 않는다. 대시보드 빌드·점검·게시와 git만 한다.
- 대시보드 공개 주소는 하나다: `scripts/dashboard_public.sh`의 비밀번호 관문 + Cloudflare Tunnel(`1.0/dashboard/URL`). 관문은 이 Mac의 `127.0.0.1:8767`을 비춘다. 비밀번호는 해시로만 둔다(`dashboard/.auth`, git에 올리지 않음).
- 새 브라우저 탭이나 창은 열지 않는다. 화면 확인은 headless 스크린숏으로만 한다.

## 기록

- research_log는 repo 맨 위 `research_log.csv`다. `scripts/note.sh <kind> "<제목>" "<내용>" [판]`으로 한 줄씩 남긴다. 결정, 숫자, GPU-시간을 짧게 적는다.
- 비용 장부는 `1.0/cost/ledger.jsonl`이다(지시 3절). 덧붙이기만 한다.

## 에이전트

- 에이전트는 나를 포함해 최대 3개다(서브에이전트 2개). 서브에이전트에게는 `1.0/directive_v2.md`의 해당 절을 읽으라고 지시한다.

## git

- 작게 자주 커밋하고 `origin`에 푸시한다. 커밋 메시지 첫 줄에 실험 번호를 쓴다(예: `1.0_B: ...`).
- 무겁거나 불필요한 것은 올리지 않는다. `.gitignore`와 `scripts/hooks/pre-commit`(1 MB 넘는 파일 거부)이 막는다.
- 판정 기준, 짝 목록, 질문 풀 해시는 본 실행 전에 따로 커밋한다(지시 4.8).
