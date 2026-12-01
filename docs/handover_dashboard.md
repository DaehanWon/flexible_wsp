# 인수인계: 실시간 대시보드 전담 (2026-12-01 18:0x KST)

이 문서를 읽는 사람은 Flexible_WSP 1.0의 실시간 대시보드를 새로 맡는 에이전트다. 지금까지의 대화를 보지 못했다고 가정하고 썼다. 이 문서와 아래 "먼저 읽을 것"만으로 일을 시작할 수 있어야 한다.

## 1. 역할 나눔

에이전트는 셋이다. 서로의 영역을 고치지 않는다.

| 누구 | 맡는 것 | 하지 않는 것 |
|---|---|---|
| 연구(메인) | 결과 분석, 근본 문제, 과제 판정, 결정. 기록은 `records/decisions.md`, `records/results/`, `records/status/` | 대시보드 코드, 게시, 스크린숏 점검 |
| 실무 | GPU 채우기, 실행 대기열(cs103·GB10·MLML) 감시와 수리, 매시간 커밋. 기록은 `records/ops/<날짜>.md` | 대시보드 코드, 게시 |
| 대시보드(너) | `1.0/dashboard/` 코드, 데이터 모으기에서 게시까지, 화면이 실제와 같은지 확인, 공개 주소 유지 | 실행을 띄우거나 끝내기, 설정(`1.0/configs/`)·도구(`1.0/tools/`)·사전 등록(`1.0/prereg/`) 고치기, `records/`에 쓰기 |

theo의 18:0x 지시가 이렇게 나눈 근거다. 연구·실무 쪽에는 "이제 대시보드는 만지지 말고 로컬 폴더에 정돈되게 잘 기록해 놔 항상"이라고 했고, 대시보드는 다른 에이전트가 전담한다고 했다.

**대시보드가 읽어야 할 숫자가 파일에 없을 때.** `records/dashboard_requests.md`에 한 줄씩 적는다. 형식은 시각, 무엇이 필요한지, 왜 필요한지다. 메인이 30분마다 하는 점검 때 읽고 처리한다.

## 2. 먼저 읽을 것 (이 순서로)

1. `docs/p.md`: 지금 따르는 지시문. 대시보드에 해당하는 곳은 아래와 같다.
   - §0 역할과 금지
   - **§0.6 서버와 자원 규칙. 다른 모든 절보다 먼저다**
   - **§5 대시보드 규격 전체(§5.0~§5.10)**
   - §10 판정 기준
   - §11 분석
   - §12 기록 형식
   - 부록 A CSS
2. `CLAUDE.md`(Flexible_WSP 맨 위): 최상위 규칙. 4번은 18:0x에 바뀌었다. 연구·실무는 대시보드를 만지지 않는다.
3. `records/README.md`: 기록 폴더의 구조와 낱말 뜻.
4. `1.0/prereg/criteria.md`: P1·P2·P3 판정 규칙과 실패 분류(§7). 대시보드의 판정 문구는 이것을 따른다.

## 3. 데이터가 흐르는 길

```
서버 3곳에서 실행이 돈다
  cs103 GPU1~4 : B·C 대기열(편집자 세션), 1.0_A CounterFact 참조선, 편집자 서버
  GB10         : 1.0_A 참조선(JSON, 코드 바꾸기, IFEval)
  MLML(bengio) : 1.0_A IFEval 선택·참조선 (Slurm, 최대 4장)
        │
        ▼  감시 데몬 1.0/ops/watch.py (Mac, 180초마다 한 바퀴)
  1) scripts/cs103.sh pull10    : cs103의 작은 파일 -> 1.0/runs/<run_id>/
                                  (manifest, progress, status, result, queue.json, pairs.json, .lock, 장부)
  2) GB10·MLML 장부             : 1.0/cost/hosts/gb10.jsonl, 1.0/cost/hosts/mlml_bengio.jsonl
  3) host_sessions·diagnostics  : GB10·MLML 실행의 세션 기록 -> 1.0/runs_hosts/<run_id>/
                                  (1.0/runs 밖에 두어 pull10의 rsync --delete가 지우지 않는다)
  4) 멈춤 점검(stalls), 끝난 잠금 정리(reap)
  5) 대시보드: build_data.py -> render.py -> check_dashboard.py -> publish.py
        │
        ▼
  1.0/dashboard/data.json  (build_data.py, 모든 숫자의 출처)
  1.0/dashboard/out/index.html  (render.py)
  out/checked.html + out/check_pass.json  (check_dashboard.py: Playwright headless, 1280px·390px, 모든 탭 점검)
  1.0/dashboard/publish/index.html, last_good.html  (publish.py: 점검을 통과한 바이트만 원자적으로 씀)
        │
        ▼
  1.0/ops/dash_server.py  127.0.0.1:8767  (screen 세션 wsp_dash)
  비밀번호 관문 scripts/dashboard_public.sh  :8771
  cloudflared 터널 wsp-dashboard  ->  공개 주소는 1.0/dashboard/URL
```

### 데이터의 원천 파일

| 파일 | 담는 것 | 누가 쓰나 |
|---|---|---|
| `1.0/runs/<run_id>/result.json`, `1.0/runs/<run_id>/sessions/<sid>/result.json` | 세션 결과(지시문 §12 형식). 시험 보상, 도구 호출, 수정 목록, 비용 | 서버의 실행. 당겨 옴 |
| `1.0/runs_hosts/<run_id>/...` | GB10·MLML 실행의 같은 파일 | 감시 데몬이 당겨 옴 |
| `1.0/runs/<run_id>/progress.json` | 단계, k/n, 마지막 진행 시각, 최대 메모리 | 실행 |
| `1.0/runs/1.0_BC_main_<N>/queue.json` | B·C 대기열의 세션 상태, 서버 상태, 동시 상한 | 대기열(`1.0/tools/schedule.py`) |
| `1.0/cost/ledger.jsonl`, `1.0/cost/hosts/*.jsonl` | 실행 시작·끝 장부(GPU, 시각). 덧붙이기만 한다 | 실행 래퍼 `1.0/tools/run.py` |
| `1.0/analysis/*.json` | 분석 노트북의 출력. P1·P2·P3 검정(`1_0_BC_tests`), 실패 분류(`1_0_A3_failures`), 크기 곡선·비용(`1_0_A1_A5`), 빠짐·중복 점검(`1_0_coverage`), 과제 거르기(`1_0_A_task_filter`), 보상 꼼수 점검(`manual_check.json`) | 메인이 노트북을 다시 돌려 갱신 |
| `1.0/prereg/tasks_1_0_B.json` | 본 실행 과제 목록(통과·탈락·이력) | 메인 |
| `records/` | 사람이 읽는 기록(결정, 현황, 결과, 운영) | 메인·실무. 대시보드는 읽기만 |

**세션을 읽는 단일 출처는 `build_data.load_sessions(root)`다.**
- 돌려주는 값은 `(sessions, dups, selection, dropped)`다.
- 세션 하나의 `s['exp']`는 짧은 키다. 실험 이름으로 거르려면 `s['_raw']['experiment']`를 쓴다.
- 분석 노트북도 이 함수를 쓴다. 대시보드와 분석이 같은 세션 집합을 보게 하려는 것이니, 이 함수의 뜻을 바꾸면 메인에게 알린다(`records/dashboard_requests.md`).

### 프로세스 (Mac)

| 무엇 | 확인 | 다시 띄우기 |
|---|---|---|
| 감시 데몬 | `1.0/ops/watch_heartbeat.json`의 `last_check_at`이 3분 안. 로그는 `1.0/ops/watch.log` | screen 세션 `wsp_watch`가 `1.0/ops/watch_loop.sh`를 돌린다. 이 고리가 `watch.py`가 죽으면 10초 뒤 다시 띄운다 |
| 대시보드 서버 | `1.0/ops/dash_server.py`(screen `wsp_dash`) | screen 세션으로 다시 띄운다 |
| 공개 관문과 터널 | `scripts/dashboard_public.sh status` | `scripts/dashboard_public.sh`(setup/stop/status) |

**주의 1: 감시 데몬은 대시보드만의 것이 아니다.** 1)~4)의 당겨오기는 연구와 실무가 쓰는 결과 파일을 채운다. 대시보드 단계를 고치다가 데몬을 멈추거나 깨뜨리면 모두가 낡은 숫자를 보게 된다.

**주의 2: 비슷하지만 다른 것.** 1.0/status/(`serve.py` 8775, 터널 `server-status`)와 `scripts/status_page.sh`는 theo의 서버 상태 페이지다. 대시보드가 아니니 건드리지 않는다. `scripts/dashboard.sh`는 예전 방식이라 지금은 쓰지 않는다.

## 4. 기록 방식 (records/)

| 위치 | 담는 것 | 쓰는 쪽 |
|---|---|---|
| `records/README.md` | 구조와 낱말 | 메인 |
| `records/decisions.md` | 결정과 까닭(근거 숫자), 시각순 | 메인 |
| `records/status/<날짜>_<HHMM>.md` | 그 시각의 서버·카드별 실행, 계획·실측 메모리, 진행, 남은 일 | 메인(30분 점검 때) |
| `records/results/<날짜>_<HHMM>_<주제>.md` | 결과 표, 읽는 법, 한계, 다음에 할 것 | 메인 |
| `records/ops/<날짜>.md` | 운영 사건 한 줄씩(교체, 시작·끝, 실패와 조치, 실측) | 실무 |
| `research_log.csv` | 덧붙이기만 하는 연구 일지 | 메인·실무 |

대시보드에 보이는 숫자는 손으로 옮겨 적지 않는다. 위 원천 파일에서 계산한다. `records/`의 문장(결정의 까닭, 결과 해석)을 대시보드에 보이고 싶으면 파일을 그대로 읽어 보인다.

## 5. 지금 상태 (18:0x)

- **B·C 대기열.** `1.0_BC_main_12`가 17:57에 떴다(커밋 a134d3c).
  - 진행은 60/482다(18:01 당겨 온 값).
  - 15과제를 돈다. 17:57에 ifeval_json_format과 counterfact_P495가 더해졌다.
  - 세션 예약은 33 GiB이고, 0.8b·2b 서버는 상주한다.
  - 동시 상한은 120b 3, 2b 2다.
  - P131과 IFEval 소문자 과제의 120b와 2B 세션이 먼저 돈다. 까닭은 `records/decisions.md` 17:5x 항목에 있다.
- **1.0_A 참조선.**
  - cs103 GPU1: `1.0_A_main_cf5`(CounterFact, 198 중 29).
  - GB10: `1.0_A_main_json_pg`, `1.0_A_main_code_pg2`.
  - MLML: IFEval 선택 shard가 끝나는 대로 실무의 자동 제출 고리가 참조선을 올린다.
- **커밋되지 않은 대시보드 변경.** `1.0/dashboard/build_data.py`, `render.py`(+44줄), `text.yaml`이 있다. 실무 에이전트가 17:37~17:43에 넣은 것이다(분석 카드, A1·A3·A5 그림, 한계 문단, 과제 수 자리표). 점검 45개를 통과해 게시됐다. 맡으면 먼저 `git diff 1.0/dashboard/`로 읽고 커밋한다.
- **게시가 18:26부터 멈춰 있다(가장 먼저 고칠 것).**
  - 증상: `check_dashboard.py`가 'HTML에 박힌 D.data = data.json' 항목에서 계속 실패하고, 게시는 마지막으로 통과한 판에 머문다.
  - 원인(실무 에이전트가 읽기만 해서 찾음, 18:3x): data.json의 세션 FLOPs 값 9개가 정수로 2^53(약 9.0×10^15)을 넘는다. 예: `sessions.6.total_flops` 34,880,019,319,784,448. 브라우저(JS)는 이 수를 정확히 담지 못하고 반올림하므로, Python 쪽 값과 같지 않다. 최근 세션의 FLOPs가 커지면서 생겼다.
  - 고치는 길(제안): `build_data.py`에서 세션과 core의 FLOPs 값(editor_flops, total_flops 등)을 data.json에 쓰기 전에 유효숫자 7자리 실수로 반올림한다(`float(f"{v:.6e}")`). 화면 표시는 이미 유효숫자 두 자리라 보이는 값은 바뀌지 않는다.
  - 18:0x 이후 메인과 실무는 대시보드 코드를 고치지 않는다. 이 일은 대시보드 담당의 첫 일이다.
- **18:0x 이후 대시보드가 바로 따라가야 할 것.**
  - 과제 수가 15다.
  - 대기열 이름이 main_12다.
  - 동시 상한(120b 3, 2b 2)과 세션 자리가 새 값이다.
  - IFEval 제목 과제가 탈락했다(`1.0/prereg/tasks_1_0_B.json`).

## 6. 반드시 지킬 것

**서버**
- cs103은 GPU1~4만 다룬다. 다른 번호의 카드는 쓰지도, 조회하지도, 화면이나 글에 적지도 않는다.
- 접속은 `scripts/cs103.sh`, `scripts/penguin.sh`, `scripts/mlml.sh`로만 한다.
- `CREDENTIAL/DONOTREAD/*`는 읽지도, 출력하지도, 보내지도 않는다(`sshpass -f`로 넘기기만).
- MLML의 squeue는 1분에 한 번까지다. 감시 데몬과 실무가 이미 부르므로, 대시보드는 당겨 온 파일만 읽는다.

**프로세스**
- 이 프로젝트가 띄운 PID만 PID로 끝낸다. sudo, systemctl, pkill, killall은 쓰지 않는다.
- 실행(세션, 대기열, 참조선)은 끝내거나 다시 띄우지 않는다. 실무의 일이고, 지시문 §0.6은 도는 실행을 멈췄다 다시 띄우는 것을 금한다.

**Mac**
- 모델 코드를 돌리지 않는다. 대시보드 빌드, 점검, 게시와 git만 한다.
- 모든 Bash는 백그라운드로 돌린다.
- 시각은 `TZ=Asia/Seoul date`로 읽은 KST만 쓴다.

**화면 확인**
- 새 브라우저 탭이나 창을 열지 않는다. headless 스크린숏(`check_dashboard.py`, Playwright)으로만 본다.

**문장 (지시문 §5.4가 기준)**
- 쉬운 한국어로, 지어낸 이름표 없이 쓴다.
- 화살표는 표 칸 안에서만 쓴다.
- 서버 이름은 "GB10"으로 쓴다. 다른 별칭은 화면에 쓰지 않는다.
- 숫자는 기록에서 다시 계산한다.

**게시**
- 점검(§5.10)을 통과한 것만 게시한다. `publish.py`가 통과한 바이트만 내보낸다.
- 실패하면 `out/check_fail.txt`를 읽고 고친다.

**건드리지 않는 파일:** theo의 `.gitignore`, `scripts/penguin.sh`, `scripts/status_page.sh`, `1.0/status/`. 커밋에도 넣지 않는다.

**git**
- 작게 자주 커밋하고 `origin`에 푸시한다.
- 커밋 메시지 첫 줄은 `dashboard: ...`로 시작한다.
- 1 MB 넘는 파일은 pre-commit 훅이 막는다.
