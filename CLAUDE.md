# Flexible_WSP

daehanwon(원대한, theo)의 연구 repo다. GitHub는 `github.com/DaehanWon/flexible_wsp`(private)이다. 연구 방식은 같은 작업 공간의 Square_Attention을 따른다.

## 목표

- AI가 다른 AI 모델의 가중치를 직접 고칠 때(Weight-Space Programming, WSP), 지금은 "나쁜 행동 하나 지우기"만 되고 "새 행동 넣기"는 거의 안 된다. 그 이유가 편집자의 능력이 아니라 **가중치를 읽기 어려운 형태로 받기 때문**인지 확인한다. 그리고 읽기 쉬운 부품 형태로 주면 새 행동도 넣을 수 있는지 본다.
- 편집자(가중치를 고치는 LLM)와 과제는 고정한다. 바꾸는 것은 편집자가 대상 모델을 들여다보는 **인터페이스** 하나이고, 네 가지를 쓴다. (a) 원시 가중치 + Python, (b) 활성값·어텐션 도구, (c) SAE 특징, (d) 파라미터 분해 부품이다. 순전파 예산은 같게 맞춘다.
- 가설은 셋이다.
  - H1: 인터페이스의 효과가 편집자를 한 단계 키우는 효과보다 크다.
  - H2: 부품 단위로 보여 주면 지우기가 아닌 편집의 성공률이 크게 오른다.
  - H3: 부품 단위 편집의 설명이 실제 메커니즘과 더 자주 맞는다.
- 연구 계획의 원문은 `notes/연구 제안 (theo 후보 2).md`, 단계별 계획은 `notes/연구 지도.md`에 있다.

## 시간

- 시간에 관한 말은 모두 KST로 한다. 보고, 기록, 커밋 메시지가 모두 해당한다.
- 서버 시계는 UTC다. 시각은 `TZ=Asia/Seoul date`로 읽은 값만 쓴다. 추측한 시각을 쓰지 않는다.

## 실행 환경: cs103의 GPU3·GPU4만

- **cs103의 GPU3(`GPU-a7b392fa-…`)과 GPU4(`GPU-6c3df329-…`)만 쓴다**(사용자 지시 2026-11-30 20:3x "너 3,4번 쓰면돼 / 저 두개만써").
  - 다른 카드는 쓰지도, 조회하지도, 말하지도 않는다. GPU0, 1·2(toy-neo), 5·6·7(넘긴 카드), MIG가 모두 해당한다.
  - penguin도 쓴다(사용자 지시 2026-11-30 "너가 펭귄도 돌려"). `scripts/penguin.sh`를 거치고, 프로젝트 폴더 `~/Flexible_WSP` 하나만 쓴다. 우리 실행 합계 115 GiB, 95°C 열 관문.
  - MLML(hinton, bengio)은 이 프로젝트가 **최대 2장**까지 쓴다. **lecun은 쓰지 않는다**(사용자 지시 2026-12-01 01:3x)(사용자 지시 2026-11-30 21:5x; 모든 프로젝트 합계 4장 상한도 지킨다). Slurm 배치 job으로만 쓰고 `scripts/mlml.sh`를 거친다. 서버 폴더는 `/work/daehan/Flexible_WSP`다.
- 접속은 `scripts/cs103.sh`로만 한다.
  - 이 스크립트가 GPU3·4 밖의 장치, `--id` 없는 nvidia-smi, 프로세스 목록 조회, sudo와 kill 계열을 막는다.
  - 서버 주소는 `../CREDENTIAL/CANREAD/CS103.md`에서 읽는다. 비밀번호 파일 `../CREDENTIAL/DONOTREAD/*`는 `sshpass -f`로 넘기기만 한다. 읽지도, 출력하지도, 보내지도 않는다.
- **서버의 프로젝트 폴더는 `/data/daehan/Flexible_WSP` 하나다**(사용자 지시 "서버각각에는 각 폴더 만들어서 제대로 정돈되게").
  - 이 프로젝트가 쓰는 것은 모두 그 안에 둔다. 공유 `/data/daehan/tmp`에 흩뜨리지 않는다.
  - 공유하는 것은 모델 캐시 `HF_HOME=/data/daehan/hf_home` 하나다.

  | 경로 | 내용 |
  |---|---|
  | `code/<A.B>/` | 올린 노트북. 서버에서 고치지 않는다 |
  | `runs/<A.B_C>/` | 실행 하나의 폴더: 실행된 노트북, `record.json`, 작은 출력 |
  | `data/` | 데이터셋, 공개 자료(`data/ext/`) |
  | `models/` | 편집한 가중치, SAE, 분해 결과처럼 큰 것 |
  | `logs/<이름>.out`, `.pid` | 백그라운드 작업 |
  | `tmp/` | TMPDIR과 모든 캐시(triton, vllm, uv, pip) |
  | `.venv/` | Python 환경 |

- 로컬 Mac에서는 모델 코드를 돌리지 않는다. 스모크 시험도 안 된다. 편집, 문법·정적 검사, git, 대시보드 스크립트만 한다.
- **OOM은 절대 내지 않는다.** 실제 크기로 먼저 재고(probe), 카드마다 우리 실행들의 측정 최대 합이 94 GiB를 넘지 않게 한다. 띄우기 전에 `scripts/cs103.sh gpus`로 확인한다.
- 오래 걸리는 일은 `scripts/cs103.sh bg`나 `nb`로 백그라운드에서 돌리고, 끝나기를 붙잡고 기다리지 않는다.
- 이 프로젝트가 띄우지 않은 프로세스는 끝내지 않는다. 프로세스는 PID로만 끝낸다.

## 코드: 노트북이 단위다

- **실험 하나 = 노트북 하나다.** `.py` 파일을 만들지 않는다. 공유 모듈도, 한 번 쓰고 버릴 스크립트도 만들지 않는다(사용자 지시 "노트북 단위로 / .py 파일 남발 절대금지").
  - 그 실험에 필요한 코드는 모두 그 노트북 안에 둔다. 데이터, 대상 모델, 편집자 하네스, 인터페이스 도구, 평가, 분석이 해당한다.
  - 노트북끼리 코드가 겹치는 것은 괜찮다.
  - `scripts/`에는 서버 운영과 기록을 맡는 shell 스크립트만 둔다.
- 새 후보는 출발한 후보의 노트북을 복사해 시작한다(처음이면 `code/template.ipynb`). 맨 위 칸에 질문, 판정 기준, 실행 설정(`CONFIG`)을 결과를 보기 전에 적는다.
- 실행은 `scripts/cs103.sh nb "code/A.B/A.B_C 제목.ipynb"` 한 번이다.
  - 서버의 nbconvert가 노트북을 그대로 실행한다. 변환한 `.py`는 만들지 않는다.
  - 실행된 노트북은 `runs/A.B_C/`에 남는다. 노트북은 환경 변수 `RUN_DIR`에 결과를 쓴다.
- **표준 결과 기록** `RUN_DIR/record.json`은 모든 노트북이 끝에 쓴다. 대시보드는 이 파일만 읽는다.
  ```json
  {"version": "0.1_A", "status": "done", "split": "test", "headline": "결과 한 줄",
   "rows": [{"interface": "a|b|c|d|none", "task": "loop|backdoor|json|length|…", "editor": "…", "target": "…",
             "episode": 0, "success": 0.0, "control_keep": 0.0, "forward_passes": 0, "params_changed": 0,
             "side_effect": 0.0, "explanation_ok": null, "context_tokens": 0, "metric_name": "…", "metric": 0.0, "baseline": 0.0}]}
  ```
  - 진행 중에는 `RUN_DIR/progress.json`(`{"stage": "...", "done": n, "total": m}`)을 고쳐 쓴다.
  - 결과 숫자는 모두 **보지 않은 시험 데이터**에서 잰다. 학습이나 편집에 쓴 문항으로 재지 않는다.
- 결과를 받아 오는 것은 `scripts/cs103.sh get A.B_C`다(20 MB 이하 파일만).

## 기록과 판(버전)

- 아이디어, 계획, 실험 시작, 결과, 결정, 코드 변경, 사고, 열린 질문은 생길 때마다 기록한다.
  - 명령은 `scripts/note.sh <kind> "<제목>" "<내용>" [판]`이고, `notes/research_log.csv`에 한 줄씩 남는다. 시각은 KST로 자동으로 찍힌다.
  - kind는 idea, plan, experiment, result, decision, improvement, change, incident, question, verify다.
  - 실패와 버린 아이디어도 남긴다.
- **판 이름은 `A.B_C 제목`이다.**
  - A는 메이저로, 사용자가 지시할 때만 올린다.
  - B는 기간이다. 연구 지도의 한 단계에서 판정이 끝나면 올린다. Square_Attention처럼 매시간 올리지는 않는다.
  - C는 그 기간의 후보로, A, B, C… 차례로 붙인다.
- 후보마다 노트 `notes/A.B/A.B_C 제목.md`와 노트북 `code/A.B/A.B_C 제목.ipynb`를 둔다(제목이 같다).
- 노트는 Obsidian 형식이고, **처음 읽는 사람이 위에서 아래로 따라올 수 있게** 쓴다(사용자 지시: 나무위키 문서처럼, 가독성이 가장 중요하다).
  - frontmatter에 `type: candidate`, `version`, `parent`(출발한 후보의 `[[링크]]`, 여럿이면 목록), `status`를 적는다.
  - 본문은 제목 단위로 쓴다: `## 개요`(두세 문장: 무엇을, 왜), `## 아이디어`, `## 실험`(설정은 표), `## 결과`(숫자는 표, 그림은 `![](figs/...)`), `## 분석`(뜻하는 것), `## 다음`.
  - 긴 문단을 이어 붙이지 않는다. 한 목록 항목에는 한 생각만 둔다. 숫자는 표로, 비교는 "기존 대비"로 적는다.
  - 각 제목 아래 첫 문장(또는 첫 목록 항목)이 대시보드 첫 화면에 나온다.
  - 후보마다 구조 다이어그램, 결과가 나오면 결과 그림을 노트에 넣는다(`code/그림.ipynb`, `dashboard/www/figs/`).
- `status` 값과 대시보드 표시는 아래와 같다.

  | status | 대시보드 표시 |
  |---|---|
  | `planned` | 계획 |
  | `building` | 준비 중 |
  | `running` | 실행 중 |
  | `analyzing` | 분석 중 |
  | `adopted` | 채택 |
  | `partial` | 일부 채택 |
  | `rejected` | 기각 |
  | `failed` | 실패·고치는 중 |
  | `stopped` | 멈춤 |

- 기간마다 `notes/A.B/A.B 계획.md`(후보 표, 판정 지표, 결론, 넘길 것)와 `notes/A.B/A.B 문헌 조사.md`를 둔다. 문헌 조사에는 날짜를 적고, 본문을 읽었는지 초록만 봤는지 표시한다.
- 시작점은 `notes/HOME.md`다. 사람이 읽는 전체 정리는 `notes/결과와 인사이트.md`이고, 큰 결과가 나오면 고친다.
- 모든 후보에 대조 실험을 둔다. 같은 편집자, 같은 대상, 같은 과제와 예산에서 바꾼 것 하나만 다르게 한다. 몇 episode 중 몇 개인지 함께 적고, 차이가 작으면 "구별 안 됨"이라고 적는다.
- 판정 지표는 기간을 시작하기 전에 정하고, 결과를 본 뒤 바꾸지 않는다.

## 연구 순환과 점검 (사용자 지시 2026-11-30 20:4x)

- 노력의 대부분을 연구에 쓴다. 한 순환은 다섯 단계다.
  1. 최신 기록을 선호 없이 객관적으로 분석한다.
  2. 근본 문제를 하나로 짚는다.
  3. 어떻게 풀지 정한다.
  4. 노트북으로 구현해 돌린다.
  5. 다시 1로 돌아간다.
- GPU 운영과 대시보드 동기화 같은 실무는 실수 없이 늘 맞아야 한다.
- 에이전트는 코디네이터를 포함해 **최대 2개**다. 서브에이전트는 한 번에 하나뿐이고, 그 한 자리는 늘 쓰고 있게 한다(빌더 → 검토자 → 문헌 조사를 이어서).
  - 검토자는 기억이 없는 새 에이전트이고, 노트와 노트북만 받는다.
  - 서로 검증해 지역 최적에 빠지지 않게 하되, 몇 분 안에 끝낸다.
- 노트북은 만든 직후 검토자가 1분 정도 가볍게 훑는다. 볼 것: 노트대로 짰는지, 시험 데이터가 새는지, 비교가 잘못됐는지, 죽을 위험이 있는지.
  - 맞는 지적만 고치고 바로 띄운다.
  - 결과는 `scripts/note.sh verify`로 남긴다.
- 명령은 모두 백그라운드로 띄우고 결과가 오면 읽는다. 순차로 붙잡고 기다리지 않는다.

## 대시보드

- `scripts/dashboard.sh`가 http://localhost:8767 에 띄운다(8765는 Square_Attention, 8766은 toy-neo).
  - Square_Attention 대시보드를 포크한 것이다. 같은 화면 틀에 지표만 WSP에 맞췄다.
  - 수집기 `dashboard/collect.sh`는 노트, 표준 결과 기록, 서버의 GPU3·4 메모리, 이 프로젝트의 작업만 읽는다. 따로 관리하는 데이터는 없다.
  - 후보가 바르게 안 나오면 대시보드가 아니라 노트나 기록이 규칙을 어긴 것이다.
- 공개 접속은 `scripts/dashboard_public.sh`(비밀번호 관문 + Cloudflare Tunnel)다. 도메인은 사용자가 정한다.
- 화면은 쉬운 우리말로 쓰고, 첫 화면은 숫자와 칩 위주로 한눈에 보이게 한다. 설명은 상세 창에서 노트 markdown을 그대로 그린다.
- 새 브라우저 탭이나 창은 열지 않는다. 화면 확인은 headless Chrome 스크린숏으로만 한다.

## git

- 의미 있는 단위마다 커밋하고 `origin`(DaehanWon/flexible_wsp)에 푸시한다.
- **무겁거나 불필요한 것은 절대 올리지 않는다**(사용자 지시).
  - `.gitignore`가 가중치, 텐서, 데이터, 체크포인트, 로그, 캐시, 비밀 파일을 막는다.
  - `scripts/hooks/pre-commit`은 1 MB가 넘는 파일과 무거운 확장자를 거부한다. `git config core.hooksPath scripts/hooks`로 켠다.
  - 커밋 전에 `git status`로 올라갈 파일을 본다.
- minjunjee의 이전 PoC(`github.com/minjunjee/Flexible_WSP`, `minjunjee/wsp-poc` branch)는 참고로만 읽는다.
