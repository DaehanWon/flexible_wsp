# Flexible_WSP

## 0. 2026-12-03 인수 뒤 규칙 (관리자 ddddewang, 이 절이 아래 모든 규칙보다 먼저다)

이 프로젝트는 2026-12-03부터 사용자 ddddewang(GitHub `minjunjee`)이 관리한다. 전임자 원대한(아래 기록의 "theo")에게서 넘겨받았다. 아래 절의 theo 규칙은 이 절과 다르지 않은 범위에서만 유효하다. 규칙이 바뀌면 이 절을 고치고 맨 끝 "바뀐 기록"에 한 줄을 더한다.

1. **orchestrator.** penguin(DGX Spark)의 `/home/penguin/Flexible_WSP`에서 도는 Claude Code 세션이 orchestrator다. 이 저장소의 clone은 `/home/penguin/Flexible_WSP/repo`이고, 자격 증명 폴더는 그 바로 위 `../CREDENTIAL/`이다.
2. **연구 방향은 사용자가 정한다(사용자 12-03 17:4x).** 무엇을 연구하고 어떤 실험을 새로 하거나 접을지, 주 판정을 무엇으로 할지 같은 큰 방향은 사용자가 정한다. orchestrator는 정해진 방향 안에서 실행, 확인, 기록, 보고를 하고, 방향에 관한 것은 제안만 한다. 아래 theo 규칙의 "스스로 정해 진행한다"는 실행의 세부(배치, 재시도, 기록 형식)에만 적용한다.
   - **정기 점검은 모두 끈다(사용자 12-03).** 30분 독립 에이전트 점검(1740초 타이머)과 15분 자가 점검(840초 타이머)을 둘 다 쓰지 않는다(`records/handover/timers.md`는 지난 기록). 사용자가 다시 켜라고 하면 켠다.
   - **대시보드를 다시 쓴다(사용자 12-03).** theo의 "대시보드는 만지지 않는다"(12-01 18:0x)를 대신한다. 공개 주소는 `minjunjee.com/dashboard/flexible_wsp`이고 Vercel(계정 minjunjee)로 올린다. 숫자는 기록(`records/`, 실행 `result.json`)에서만 가져온다.
     - 올리는 길: `minjunjee/profile-site` 저장소의 `dashboard/flexible_wsp/index.html`에 커밋하면 Vercel이 배포한다. 페이지에 로그인은 넣지 않는다. 빌드는 `1.0/dashboard/build_profile.py`, 게시는 `bash 1.0/dashboard/publish_profile.sh`(그 파일 하나만 커밋한다. 같은 저장소에 다른 세션이 `dashboard/cMeMo`를 푸시하므로 pull --rebase를 거친다). profile-site의 커밋 작성자는 cMeMo와 같은 GitHub 계정 메일이어야 Vercel이 배포한다(12-03 18:3x 확인: 다른 메일로 한 커밋은 배포되지 않았다. `/home/penguin/profile-site`의 git config에 맞춰 두었다). 실행이 끝날 때마다 다시 게시하는 감시는 `nohup bash 1.0/dashboard/watch_profile.sh >> /home/penguin/Flexible_WSP/logs/watch_profile.log 2>&1 &`, 멈출 때는 `touch 1.0/ops/m13/flags/watch_profile_stop`.
     - **흐름이 보이게 판(버전)별로 보인다.** 판마다 무엇을 바꿨고 왜 바꿨고 무엇이 나왔는지를 이어서 보인다.
     - **표에는 정보를 많이 적는다.** 그 실험을 위해 계획한 표(사전 등록한 표)가 있으면 그 표의 칸을 모두 채운다. 값이 없는 칸은 빈칸으로 두지 않고 "아직 없음" 또는 "돌리지 않음(까닭)"으로 적는다.
     - **비용 기준은 무조건 FLOPs다.** GPU-시간, 벽시계 시간, 학습값 수는 보조로만 적는다. 지난 실행은 기록(토큰 수, 걸음 수, 모델 크기)에서 FLOPs를 역산하고 셈 식을 함께 적는다. 앞으로 띄우는 실행은 FLOPs를 직접 세어 `result.json`에 남긴다.
     - **다른 basis에서 나온 값을 같은 값처럼 견주지 않는다. 절대로.** 견주는 표와 문장마다 같게 둔 것(모델, 자료, 사례·문항, 시드, 평가 방식, 예산 등)과 다르게 둔 것을 적고, 그 기준에서 값이 어떻게 다르게 나왔는지를 적는다. basis가 다른 값은 같은 열이나 같은 차이 계산에 넣지 않는다.
     - **한 표 안의 실험은 같은 종류의 GPU에서 돌린다(사용자 12-03).** 이미 다른 GPU에서 나온 값은 일단 같은 표에 함께 적되 행마다 GPU를 적고 다른 점을 밝힌다. 사용자가 읽고 재현 실험을 돌릴지 정한다.
     - 모양은 `minjunjee.com/dashboard/cMeMo`를 따른다(한눈에 탭의 버전 표, 버전 탭마다 보고 싶은 것·예시·같은 조건·결과·표로 보기·비용 표·판정). 판 사이의 흐름은 "바꾼 것 / 바꾼 이유 / 결과"로 짧게 적는다.
     - 독자는 사용자와 전임자다.
     - **갱신은 실행(run)이 끝날 때마다 한다.** 표 틀은 실험을 띄울 때 미리 만들어 두고, 실행이 끝나면 그 칸을 채워 다시 게시한다.
3. **GPU를 쓰는 순서(사용자 12-03).** 새 작업은 이 순서로 올린다.
   1. cs103의 RTX PRO 6000 Blackwell 98 GB, **GPU 1~7번**. 0번과 MIG는 쓰지도 조회하지도 않는다. 조회는 `nvidia-smi -i 1,2,3,4,5,6,7 ...`로 한다. 이 서버는 사용자와 전임자 둘만 쓴다.
      - **GPU 6번은 써도 된다(사용자 12-04 14:5x "6번까지 써도 돼"). 7번은 계속 쓰지 않는다**(사용자 12-03 17:3x: 다른 연구가 쓰고 있다). 6번은 `1.0/ops/m13/flags/gpu6_ok`로 열고 런처 s가 이 표시가 있을 때 6번만 더한다. 7번까지 열 때는 사용자가 알려 준 뒤 `gpu67_ok`를 커밋한다.
   2. penguin의 DGX Spark(GB10). cs103에 자리가 없을 때 쓴다.
   3. MLML bengio(A6000 48 GB). 위 둘이 다 찼을 때 Slurm으로 쓴다.
4. **접속은 ssh key로만 한다. 비밀번호와 sshpass는 쓰지 않는다.** 별칭은 penguin의 `~/.ssh/config`에 있다.
   - `ssh cs103`: `ubuntu@cs103.kaist.ac.kr`, key `~/.ssh/id_ed25519_cs103_wsp`. 프로젝트 폴더 `/data/daehan/Flexible_WSP`에 쓸 수 있다.
   - `ssh bengio`: `ddddewang@143.248.135.34`, key `~/.ssh/id_ed25519_mlml_wsp`. 작업 폴더 `/work/ddddewang/Flexible_WSP`. hinton에는 아직 key가 없다. 전임자 계정(daehan, `/work/daehan`)과 `scripts/mlml.sh`, `scripts/cs103.sh`의 sshpass 경로는 쓰지 않는다.
   - GitHub: `git@github.com`, key `~/.ssh/id_ed25519_github`(계정 minjunjee, collaborator).
   - `../CREDENTIAL/DONOTREAD/*`는 읽지도, 출력하지도, 쓰지도 않는다. 새 서버가 필요하면 사용자가 직접 `ssh-copy-id`로 key를 등록한다.
5. **penguin 안전 관문(전임자 12-03).** 통합 메모리는 128 GB(`free -g`로 121 GiB)이고 기계 전체 115 GiB를 넘기지 않는다. 온도는 95°C 이하로 유지하고 계속 확인한다. **100°C가 마지노선이고, 넘으면 장비가 죽는다.** 띄우기 전과 도는 동안 `nvidia-smi --query-gpu=temperature.gpu`, `/sys/class/thermal/thermal_zone*/temp`의 최댓값, `free -g`를 본다.
6. **MLML(bengio) 규칙.** 서버 지침 `/etc/slurm/templates/gpu-agent-guide.md`가 이 파일보다 우선한다. GPU는 `sbatch -p bengio --gres=gpu:1 -t <시간> --mem=<메모리>`로만 쓴다(`-t` 없으면 거절). 세 서버 합쳐 4장 이하, lecun 금지, `srun --pty`·`salloc` 금지, 큐 조회는 1분에 한 번 이하, `scontrol show assoc_mgr` 절대 금지(controller가 죽는다), `/data`에 쓰지 않는다, job 이름은 `fwsp_`로 시작한다. 12-03 17:2x에 시험 job 3567이 A6000 한 장을 받아 정상 종료했다.
7. **cs103 런처(12-04 17:2x부터 u).** 지금 도는 것은 `nohup bash 1.0/ops/m13/v9_cs103u.sh >> 1.0/ops/m13/v9_cs103.log 2>&1 &`이고, 멈출 때는 `touch 1.0/ops/m13/flags/v9_cs103u_stop`이다. u는 t에서 카드·잠금·실행 목록 읽기가 실패하면 10초 간격으로 세 번까지 다시 읽는다(t는 cs103 ssh가 간헐적으로 끊길 때마다 120초씩 회차를 건너뛰었다). t의 멈춤 표시 v9_cs103t_stop은 그대로 둔다. 아래는 t의 기록이다. (17:14부터 t) t는 s에 두 가지를 더했다: 매 회 메모리를 가장 적게 쓰는 카드부터 고른다(s는 1·3·4·2·5·6 고정 순서라 한 회에 하나씩 띄우고 카드마다 120초 기다리는 규칙과 겹쳐 1·3·4번만 받고 2·5·6번이 비었다), 검증에서 나온 작업 크기(1.1_SC_gc_* 36, XINTERF·POSMASK의 LoRA 24, 그 밖의 XINTERF·OOD·POSMASK 16)를 쓴다. s의 멈춤 표시 v9_cs103s_stop은 그대로 둔다. 아래는 s의 기록이다. (15:05부터 s) s는 r에 `flags/gpu6_ok`일 때 GPU6만 더한 것이다(r의 멈춤 표시 v9_cs103r_stop은 그대로 둔다: r는 s를 막지 못하므로 함께 돌면 안 된다). 평가 문은 `1.0/ops/m13/ge_gate_watch.sh`(nohup, 로그 logs/ge_gate_watch.log)가 연다. 아래는 r의 기록이다. r는 q에 1.1_MECHG2_* 14 GiB, 1.1_RS_v9gate_* 36 GiB를 더했다. q는 p에서 방법 G 팔별 크기를 나눴다(kl·gatekl 28 GiB, gate 14 GiB). 런처는 자리가 없는 첫 줄에서 회차를 멈추므로, 먼저 돌릴 작업은 작업 목록의 큰 줄보다 앞에 둔다. p는 o에 Qwen2.5-0.5B 작업(1.1_MECHG_*, 1.1_MECHS_*) 10 GiB를 더했다. o는 n에 실험 B 참조선(1.1_MECHB_ref_*) 33 GiB를 더했다. n은 m에서 해부·누수 작업(1.1_MECHT*, 1.1_MECHB*, 1.1_LEAK*)의 크기 추정을 실측에 맞춰 24 GiB로 낮춘 것이다(카드당 3개). 그 전 m: m은 l과 같고, 카드 읽기 확인을 '우리 작업 RUNNING 줄'에서 '디스크 줄'로 바꿨다. l은 우리 작업이 하나도 없으면 매 회를 건너뛰었다. 아래는 l의 기록이다. (12-03 17:34부터 l) penguin의 `repo`에서 `nohup bash 1.0/ops/m13/v9_cs103l.sh >> 1.0/ops/m13/v9_cs103.log 2>&1 &`로 돈다. `v9_cs103k.sh`를 복사해 접속만 `scripts/cs103k.sh`(ssh key, 비밀번호 파일 없음)로 바꾸고, 6·7번은 `gpu67_ok` 표시로 막았다. 멈출 때는 `touch 1.0/ops/m13/flags/v9_cs103l_stop`. 옛 런처 k는 `v9_cs103k_stop`으로 막아 두었다. MLML 대기열, hostsync2, cfp_auto6, watch_fetch2는 sshpass와 전임자 계정을 쓰므로 아직 다시 띄우지 않았다.
8. **git.** 이 저장소의 main에 커밋한다(아래 git 절의 순서: 고치기 → 고친 파일만 add → commit → `git pull --rebase --autostash origin main` → push → fetch 뒤 HEAD == origin/main 확인). 전임자의 옛 Mac 세션도 12-03 17시 무렵까지 main에 푸시했으므로, 같은 파일을 동시에 고치지 않게 조심한다. `.gitignore`와 `scripts/hooks/pre-commit`(`git config core.hooksPath scripts/hooks`)이 1 MB 넘는 파일, 가중치, 자격 증명을 막는다.


## 최상위 규칙 (theo가 직접 말한 것, 다른 모든 규칙보다 먼저, 2026-12-01)

1. **기본 언어는 한국어다.** 사용자에게 보이는 모든 글이 한국어다. 최종 답, 도구 호출 사이 한 줄 보고, 맥락 요약 뒤 첫 답도 마찬가지다. 코드, 명령, 식별자만 원문 그대로 둔다.
2. **모든 Bash는 백그라운드로 실행한다.** 결과를 기다리느라 명령을 앞에서 붙잡지 않는다. 완료 알림이 오면 읽는다.
3. **theo에게 요청이나 질문을 보내지 않는다. 항상 스스로 판단해 진행한다**(theo, 12-01 15:0x: "앞으로 요청이런거 보내지말고 알아서 판단해서 진행해 항상"). 결정과 까닭은 research_log에 남기고 대시보드에 보인다. 요청 상자 원본 `1.0/ops/requests.yaml`은 지난 기록으로만 둔다(open은 비움). theo가 대시보드에 직접 남긴 답(`1.0/ops/requests_events.jsonl`)은 바로 따른다.
4. **대시보드는 이제 만지지 않는다. 기록은 로컬 `records/`에 정돈해서 항상 남긴다**(theo, 12-01 18:0x: "너 이제 대시보드는 만지지 말고 로컬 폴더에 정돈되게 잘 기록해 놔 항상"). 구조는 `records/README.md`에 있다. 결정은 `decisions.md`, 현황은 `status/`, 결과와 분석은 `results/`, 운영 사건은 `ops/`에 둔다. 메인과 실무 에이전트 모두 대시보드 코드, 게시, 스크린숏 점검을 하지 않는다. 아래 줄들은 18:0x 이전 규칙으로, 지난 기록으로만 둔다.
   - (이전) **대시보드는 늘 실제와 같고 바로 반영된다.**
   - 감시 데몬이 3분마다 다시 빌드해 게시한다.
   - 요청 상자는 페이지가 열릴 때와 30초마다 서버에서 다시 읽는다.
   - 새 빌드가 게시되면 열려 있는 페이지가 스스로 새로고침한다.
   - 실험, 분석, 그림, 후보마다 클릭하면 상세 보기가 뜬다. 0.x 대시보드의 아이디어 상세 보기와 같은 방식이다.
   - 그림은 정적 이미지가 아니다. HTML 상호작용 그래프로, theo가 확대, 축 조정, 로그 축을 직접 할 수 있다. 다이어그램은 필요 없다.
5. **GPU를 놀리지 않는다.**
   - 쓰는 자원은 cs103 GPU1~7, penguin, MLML 4장이다(0절, 사용자 12-03. 그 전에는 theo 12-03의 GPU1~5). 4장 제한은 MLML에만 있다.
   - 서로 다른 실험을 동시에 돌린다.
   - 카드 한 장에 메모리 여유(카드의 90%) 안에서 여러 프로세스를 올린다.
6. **벤치마크는 여러 개를 동시에 쓴다.**
   - JSON 하나로 하지 않는다.
   - 기존 벤치마크(IWIBench 여러 과제군, IFEval, CounterFact 등)를 이 설정에 맞게 바꿔 써도 된다.
   - 데이터나 자원이 필요하면 대시보드 요청 상자로 theo에게 요청한다.
7. **에이전트 수와 모델(theo 12-03 13:0x, 14:0x).** 에이전트는 독립 검증·점검 에이전트까지 모두 합쳐 나를 포함해 5개 이내다. **모든 에이전트는 Opus로 띄운다**(theo 14:0x 최신 지시. 13:1x의 "연구·생각이 필요한 에이전트는 Fable" 규칙을 대신한다). 실무 에이전트는 GPU 채우기, 대기열·실행 감시와 수리, 기록 정확성, 커밋을 맡는다. 나는 결과 분석, 근본 문제, 성능 개선 설계, 과제 판정을 한다. (12-01 16:4x의 "나와 실무 에이전트 하나" 규칙을 대신한다.)
8. **알아서 정할 수 있는 것은 타당한 방법으로 정해 진행하고, 이유를 기록한다.** 예: Qwen3.5 생각 모드는 세 크기 모두 켬. 판정 모델 API 없이 프로그램 채점 과제를 먼저 한다.
9. **결과가 제대로 나오게 한다.** 숫자는 기록에서 다시 계산하고, 결과를 믿기 전에 직접 확인한다.
10. 지우거나 되돌리기 어려운 일은 먼저 확인한다. 디스크 정리는 theo가 확인하고 지시한 것만 한다.
11. **불미스러운 일이 절대 생기지 않게 한다**(theo, 12-01 04:3x). 에이전트 모두가 지킨다.
    - **메모리:** 띄우기 전에 `memory.free`로 확인한다. 카드 합계는 90% 이하로 둔다. 메모리 초과(OOM)로 죽는 실행이 없게 한다.
    - **프로세스:** 이 프로젝트가 띄운 PID만 끝낸다. 다른 사람, 다른 프로젝트, theo의 다른 세션(서버 상태 페이지 등)은 건드리지 않는다.
    - **서버 규칙:**
      - cs103은 GPU1~7을 쓴다(0절, 사용자 12-03). GPU0·MIG는 쓰지도, 조회하지도 않는다. (아래 괄호는 그 전의 GPU5 기록이다.) (GPU5는 theo 2026-12-03 02:2x: "gpu cs103 5번도 써도돼. process 다 없어지면 사용 바로시작" — 그 카드의 프로세스가 사라진 뒤부터 쓴다. 1.0/ops/m13/flags/gpu5_free 관문.)
      - MLML은 Slurm 배치로만 최대 4장 쓴다. lecun은 쓰지 않는다. squeue는 1분에 한 번까지다.
      - penguin은 기계 전체 115 GiB(지금 쓰는 메모리 + 새 작업의 한도 ≤ 115)와 95°C 관문을 지킨다.
    - **디스크:** 큰 것을 쓰기 전에 여유를 확인한다. 지우는 것은 theo가 지시한 것만 한다. 기록(장부, 결과, research_log)은 덧붙이기만 한다.
    - **자격 증명:** `CREDENTIAL/DONOTREAD`는 읽지도, 보내지도 않는다. 비밀번호와 키를 채팅이나 커밋에 남기지 않는다.
    - **확신이 없는 일:** 묻지 않는다. 되돌릴 수 있는 타당한 쪽을 골라 진행하고 까닭을 기록한다. 되돌리기 어려운 일(데이터 지우기, 남의 프로세스, 허락받지 않은 자격 증명 사용)은 하지 않고 다른 길을 찾는다.
12. **검증한 뒤에 띄운다**(theo, 12-01 04:3x). 점검 실행을 디버깅에 쓰지 않는다.
    - 새 코드나 고친 코드는 띄우기 전에 정적 점검, `--dry-run`, 메모리 계획(카드 90% 안)을 통과해야 한다.
    - 처음 띄우는 작업 종류, 그리고 본 실행에 쓰일 코드는 새 독립 검증 에이전트가 설계와 코드를 확인해 통과시킨 뒤에만 띄운다. 검증 지적은 직접 확인한 뒤 고칠 것만 고치고, 결과는 `records/results/`의 계획 문서에 적는다.
    - 실패한 실행은 원인을 적고, 고치고, 검증한 뒤 다시 띄운다.

daehanwon(원대한, theo)의 연구 repo다. GitHub 저장소는 `https://github.com/DaehanWon/flexible_wsp`(private) 하나이고, main 브랜치만 쓴다. 처음 보는 사람은 최상위 `README.md`부터 읽는다.

## 지금 따르는 지시: 1.1

- **지시 파일은 셋이다.** 서로 다르면 나중 것이 이긴다.
  1. `1.0/directive_v2.md`(theo, 2026-12-01): 기본 규칙(실행, 기록, 비용 장부, 사전 등록). 일을 시작할 때마다 다시 읽는다.
  2. `records/handover/theo_지시_12-03.md`: 12-03에 theo가 준 목표, 점검, 설계, 글쓰기, 저장소 지시.
  3. `records/handover/memory/MEMORY.md`와 거기서 가리키는 기억 파일: theo의 피드백 전체.
  - 지시가 "theo에게 알린다/묻는다"라고 한 곳과 적힌 대로 할 수 없는 곳은 가장 타당한 방법을 스스로 정해 진행하고 까닭을 기록한다(theo 12-01 15:0x).
- **목표(theo 12-02, 12-03).** 가중치를 직접 프로그래밍하는 방법에서 비용을 확실히 낮추고, 넣을 수 있는 행동의 범위를 확실히 넓힌다. 편집자 모델은 꼭 필요한 곳에만 작은 모델로 쓴다. 비교 상대는 다른 가중치 프로그래밍 방법(ROME/MEMIT/AlphaEdit, LoRA·미세조정, steering/ReFT, TIES/Task arithmetic 합치기)이고, 기준은 프론티어 수준이다.
- 할 일: 실험을 돌린다, 분석을 계산한다, 결과와 판정을 `records/`에 정확히 남긴다(대시보드는 4번 규칙대로 만지지 않는다).
- **theo가 시키지 않은 문서는 만들지 않는다.** 사람이 읽는 정리는 `records/`다(theo 12-01 18:0x, 대시보드 대신). 실험마다 남기는 것은 지시 12절의 `result.json`과 `1.0/runs/<run_id>/`의 파일뿐이다.
- 타임라인, 실험을 접거나 줄이는 결정도 스스로 정하고 까닭을 기록한다(theo 12-01 15:0x). 마감은 2026-12-05(토) KST다.
- 코드는 `1.0/` 안에 둔다. 1.1의 실행 번호는 `1.1_<이름>` 꼴이다(예: `1.1_V9NL412_cf1`). 실험을 띄울 때마다 `records/results/2026-12-03_1.1_실험_목록.md`에 한 줄을 더한다.
- 0.x 자료는 `archive/0.x/`에 얼려 두었다(얼린 커밋 b8c81e8). 고치지 않는다. 0.x에서 쓴 GPU-시간은 `archive/0.x/cost_final.jsonl`에 있다.
- 코드: 오래 도는 실행은 스크립트로만 돌린다(`1.0/tools/run.py` 래퍼를 거친다). 노트북은 분석에만 쓴다(지시 4.2). 예전의 "노트북만, .py 금지" 규칙은 1.0에서 쓰지 않는다.
- 점검(theo 12-03, 사용자 12-03에 둘 다 끔, 0절 2번): 15분마다 내가, 30분마다 새 독립 에이전트가 점검한다. 크론과 sleep 타이머로 강제한다(`records/handover/timers.md`). 새 코드는 띄우기 전에 독립 검증을 거친다(12번).

## 시간

- 시간에 관한 말은 모두 KST로 한다. 보고, 기록, 커밋 메시지가 모두 해당한다.
- 서버 시계는 UTC다. 시각은 `TZ=Asia/Seoul date`로 읽은 값만 쓴다. 추측한 시각을 쓰지 않는다.

## 서버와 안전 (지시에 없는 것은 그대로 지킨다)

- **cs103의 GPU1~7을 쓴다**(0절, 사용자 12-03. 그 전: GPU1~4는 theo 2026-12-01 02:4x, GPU5는 2026-12-03 02:2x부터). UUID는 `scripts/cs103.sh`에 있다. GPU0과 MIG는 쓰지도, 조회하지도 않는다.
- penguin(NVIDIA DGX Spark, GB10, CPU와 GPU가 121 GiB를 함께 씀)도 쓴다. `scripts/penguin.sh`를 거치고 폴더는 `/home/penguin/Flexible_WSP` 하나다. 기계 전체 115 GiB(지금 쓰는 메모리 + 새 작업의 한도 ≤ 115), 95°C 열 관문. 우리 작업(systemd scope `fwsp-<이름>`)만 멈춘다.
- 쓸 수 있는 자원과 쓰는 순서는 0절 2번을 따른다: cs103 GPU1~7, penguin, MLML 최대 4장.
- MLML(hinton, bengio)은 이 프로젝트가 최대 4장까지 쓴다. **lecun은 쓰지 않는다.** Slurm 배치 job으로만 쓴다. 12-03부터는 `ssh bengio`(ddddewang)로 접속하고 폴더는 `/work/ddddewang/Flexible_WSP`다(0절). 예전의 `scripts/mlml.sh`와 `/work/daehan`은 전임자 계정용이다.
- 접속은 0절 3번의 ssh key 별칭으로만 한다(12-03부터). 예전에는 `scripts/cs103.sh`가 `sshpass -f`로 비밀번호 파일을 넘겼으나 더 쓰지 않는다. `../CREDENTIAL/DONOTREAD/*`는 읽지도, 출력하지도, 보내지도 않는다.
- 서버의 프로젝트 폴더는 `/data/daehan/Flexible_WSP` 하나다. 공유하는 것은 모델 캐시 `HF_HOME=/data/daehan/hf_home` 하나다.
- 우리 프로세스의 메모리는 프로세스 안에서 잰다(`torch.cuda.max_memory_allocated()`). `scripts/cs103.sh`는 프로세스 목록 조회와 `--query-compute-apps`를 막는다(theo의 예전 지시). 카드에 올릴지는 `memory.free`로 정한다(지시 4.3).
- 이 프로젝트가 띄우지 않은 프로세스는 끝내지 않는다. 프로세스는 PID로만 끝낸다. sudo, systemctl, pkill, killall은 쓰지 않는다.
- 다른 프로젝트(Square_Attention, toy-neo, ComplexiT_WoT)의 파일, 프로세스, 자동화를 건드리지 않는다.
- 로컬 Mac에서는 모델 코드를 돌리지 않는다. git, 정적 점검, 서버 접속 스크립트만 쓴다.
- 대시보드 공개 주소는 하나다: `scripts/dashboard_public.sh`의 비밀번호 관문 + Cloudflare Tunnel(`1.0/dashboard/URL`). 관문은 이 Mac의 `127.0.0.1:8767`을 비춘다. 비밀번호는 해시로만 둔다(`dashboard/.auth`, git에 올리지 않음).
- 새 브라우저 탭이나 창은 열지 않는다. 화면 확인은 headless 스크린숏으로만 한다.

## 기록

- research_log는 repo 맨 위 `research_log.csv`다. `scripts/note.sh <kind> "<제목>" "<내용>" [판]`으로 한 줄씩 남긴다. 결정, 숫자, GPU-시간을 짧게 적는다.
- 비용 장부는 `1.0/cost/ledger.jsonl`이다(지시 3절). 덧붙이기만 한다.

## 에이전트

- 에이전트 수는 위 7번을 따른다(모두 합쳐 나 포함 5개 이내, 모두 Opus; theo 12-03 14:0x). 실무는 에이전트에게 맡긴다. 지시 4.9의 "다른 에이전트나 새 세션의 검토"는 새 독립 검증 에이전트가 한다.

## git

- **새 git 브랜치를 만들지 않는다. 모든 커밋은 main에만 한다**(theo 12-03, 강제 규칙). 방법 변형의 코드는 브랜치 대신 `1.1/variants/<이름>/`에 두고 `1.1/variants/INDEX.txt`에 적는다. 원격에 남은 옛 `daehanwon/1.1-*` 브랜치는 지난 기록으로만 읽는다.
- 고치기 → 커밋 → `git pull --rebase --autostash origin main` → push → `git fetch` 뒤 HEAD와 origin/main이 같은지 확인을 한 명령 안에서 끝낸다. 작업과 푸시를 나누지 않는다(theo 12-03 12:53).
- `git add`는 고친 파일만 이름으로 지정한다. 다른 세션이 고치는 중인 파일을 함께 올리지 않는다.
- 작게 자주 커밋한다. 커밋 메시지 첫 줄에 실험 번호를 쓴다(예: `1.1 v9nL: ...`).
- 무겁거나 불필요한 것은 올리지 않는다. `.gitignore`와 `scripts/hooks/pre-commit`(1 MB 넘는 파일 거부)이 막는다.
- 판정 기준, 짝 목록, 질문 풀 해시는 본 실행 전에 따로 커밋한다(지시 4.8).

## 바뀐 기록

- 2026-12-03 (ddddewang): 0절을 더했다. 관리자 변경, cs103 GPU1~7, GPU 쓰는 순서(cs103, penguin, MLML), ssh key 접속, penguin 100°C 마지노선, MLML 본인 계정. 아래 절에서 이와 부딪치는 GPU·접속 줄을 고쳤다.
- 2026-12-03 17:4x (ddddewang): GPU 6·7번은 다른 연구가 끝날 때까지 쓰지 않는다(`gpu67_ok` 표시로 연다). 런처를 penguin의 `v9_cs103l.sh`(ssh key)로 옮겼다.
- 2026-12-03 17:5x (ddddewang): 연구의 큰 방향은 사용자가 정한다. 30분 독립 에이전트 점검을 껐다. 대시보드를 다시 쓰고 minjunjee.com/dashboard/flexible_wsp(Vercel)에 올린다.
- 2026-12-03 18:0x (ddddewang): 15분 자가 점검도 껐다. 대시보드 규칙을 더했다: 판별 흐름, 정보 많은 표(계획한 표의 칸을 다 채움), 비용은 FLOPs, 다른 basis 값을 같은 값처럼 견주지 않음(같게 둔 것과 다르게 둔 것을 적음).
- 2026-12-03 18:1x (ddddewang): 한 표의 실험은 같은 종류 GPU, cMeMo 대시보드 모양, 독자는 사용자와 전임자, 갱신은 실행이 끝날 때마다.
- 2026-12-03 21:1x (ddddewang 운영): 런처를 l에서 m으로 바꿨다(우리 작업이 없을 때 회차를 건너뛰던 결함). cs103 ssh가 간헐적으로 시간 초과된다.
- 2026-12-04 01:1x (ddddewang: 오늘 16:00까지 자율 연구, 실험 전 GPU 최적화 점검): 런처 n(작업 크기를 실측에 맞춤). 결과가 나올 때마다 푸시하고 대시보드를 갱신한다.
- 2026-12-04 14:5x (ddddewang): GPU 6번 사용 허락(7번은 그대로 제외). 런처 s(r + gpu6_ok일 때 GPU6).
- 2026-12-04 17:14 (ddddewang 운영): 런처 t(빈 카드부터 고름, 검증에서 나온 작업 크기). s는 고정 순서 때문에 2·5·6번을 비워 두었다.
- 2026-12-04 17:2x (ddddewang 운영): 런처 u(읽기 실패 시 10초 간격 세 번 다시 읽음).
