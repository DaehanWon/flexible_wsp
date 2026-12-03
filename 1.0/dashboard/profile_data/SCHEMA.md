# 공개 대시보드 자료 양식 (minjunjee.com/dashboard/flexible_wsp)

`build_profile.py`가 이 폴더의 JSON을 읽어 페이지를 만든다. 모양은 `/home/penguin/profile-site/dashboard/cMeMo/index.html`(minjunjee.com/dashboard/cMeMo)을 따른다. 그 파일을 먼저 열어 "한눈에" 탭의 버전 표와 v1.0 탭(보고 싶은 것, 예시, 같은 조건, 결과, 표로 보기, 비용 표, 판정)을 본다.

## 지킬 것 (사용자 2026-12-03, repo/CLAUDE.md 0절 2번)

1. **숫자는 기록에서만.** `records/`의 문서, 계획 문서 `records/results/2026-12-01_2222_1.1_방법론_사전_계획.md`(이하 "계획"), 실행 파일(`1.0/runs/<run_id>/result.json`, `sessions/*/result.json`, `status.json`). 가능하면 실행 파일에서 다시 계산해 계획의 값과 맞는지 본다. 다르면 둘 다 적고 `note`에 차이를 쓴다. 지어낸 값, 어림한 값은 쓰지 않는다.
2. **비용은 FLOPs.** GPU-시간, 벽시계, 학습값 수는 보조 열이다. FLOPs 칸은 `flops.json`(FLOPs 담당)이 채운다. 표 담당은 각 행이 어느 실행(run_id)과 어느 팔(arm, 세션 result.json에 적힌 방법 이름)에서 나왔는지를 `flops_ref`에 정확히 적는다.
3. **다른 basis를 같은 값처럼 견주지 않는다. 절대로.** 표마다 `same`(같게 둔 것)과 `varied`(다르게 둔 것)를 적는다. 한 행이 표의 다른 행과 basis가 다르면(GPU 종류, 기계, 사례·문항 묶음, 시드, 평가 split, 채점 방식, 모델 정밀도, 코드 판 등) 그 행에 `basis_diff`로 무엇이 다른지 적고 `group`을 "basis가 다른 값"으로 둔다. 값은 지우지 않고 함께 적는다(사용자가 읽고 재현 실험 여부를 정한다).
4. **한 표의 행마다 GPU 종류를 적는다.** cs103 = "RTX PRO 6000", MLML = "A6000", penguin = "GB10". `1.0/cost/ledger.jsonl`의 `gpu_type`, `host`(aiclass = cs103)나 status.json의 host로 확인한다. 장부는 `/home/penguin/Flexible_WSP/flexible_wsp/1.0/cost/ledger.jsonl`(옛 Mac 사본, 17시까지)에 있다.
5. **빈칸을 두지 않는다.** 값이 없으면 `"아직 없음"`, 도는 중이면 `"도는 중"`과 `runs`, 돌릴 계획이 없으면 `"돌리지 않음"`과 `note`에 까닭.
6. **그 실험을 위해 계획한 표가 있으면 그 표의 행과 열을 모두 만든다.** 계획의 사전 등록 절(제목에 "사전 등록")에 적힌 팔, 지표, 판정 규칙이 기준이다. 나중에 덧붙인 지표도 열로 더한다.
7. **말투.** 한국어, 짧은 평서문. 판 사이 흐름은 "바꾼 것 / 바꾼 이유 / 결과" 세 칸으로 적는다. 질문형 제목, 꾸밈말, 자화자찬, 스스로 지은 줄임말을 쓰지 않는다. 분야 용어(LoRA, RegMean, TIES, AlphaEdit, down_proj 등)는 원어 그대로. 결과 문장에는 값과 조건을 함께 쓴다("+0.020, 하한 −0.006, 과제군 10개").
8. **출처.** 칸마다 `src`(계획 절 제목 앞부분 "계획 §12-03 17:02", 파일 경로, 또는 run_id). 독자가 따라가 확인할 수 있어야 한다.

## 하지 말 것

- `records/`, 계획 문서, research_log, 장부를 고치지 않는다(덧붙이기 전용 기록). 쓰는 곳은 이 폴더(`1.0/dashboard/profile_data/`)의 자기 담당 파일뿐이다. git commit·push는 하지 않는다(orchestrator가 한다).
- GPU 작업을 띄우거나 프로세스를 끝내지 않는다. cs103은 읽기만 한다: `ssh cs103 '<명령>'`(key 별칭, 프로젝트 폴더 `/data/daehan/Flexible_WSP`). `nvidia-smi`를 부르지 않는다(필요 없음). MLML(bengio)에는 접속하지 않는다. MLML 실행 기록은 cs103의 `1.0/runs_hosts/<run_id>/`나 `1.0/runs/mlml/`에 동기화된 사본을 읽는다.
- `/home/penguin/Flexible_WSP/CREDENTIAL/DONOTREAD/`는 열지 않는다.

## 파일

### `versions.json` (흐름 담당)

```json
{
  "intro": {"what": "이 연구가 하는 일(3~5문장, 쉬운 말)", "example": "규칙 하나가 들어가는 구체적 예(입력, 편집, 출력)",
            "goal": "목표와 비교 상대, 마감", "src": ["..."]},
  "versions": [
    {"id": "1.1-v9", "level": "project|method|stage", "title": "짧은 이름", "period": "12-02 03시~12-02 18시",
     "changed": "바꾼 것", "why": "바꾼 이유", "result": "결과(값과 조건)", "status": "끝|진행 중|보류|접음",
     "experiments": ["experiments/*.json의 id"], "src": ["계획 §12-02 ...", "..."]}
  ],
  "legend": "(ours) 우리 방법 · (paper) 기존 방법을 같은 조건으로 다시 돌린 것 · (mixed) 섞은 것"
}
```

`versions`는 시간 순서다. 0.x → 1.0 → 1.1의 큰 판, 그리고 1.1 안의 방법 판(v7, v8, v9, v9 변형들, 4~12층 v9nL412, v10 등)과 연구 단계를 흐름이 보이게 잇는다. 접은 판도 넣는다(status "접음", why에 까닭).

### `experiments/<id>.json` (표 담당, 실험 하나에 파일 하나)

```json
{
  "id": "merge_rules", "version": "versions.json의 id", "title": "탭/절 제목", "order": 30,
  "question": "보고 싶은 것(1~3문장)",
  "example": "구체적 사례 하나(선택)",
  "same": ["대상 모델 gemma-3-4b-it bf16", "규칙 16개 묶음(목록 해시 ...)", "..."],
  "varied": ["합치는 방법", "편집 꼴"],
  "metric_notes": "지표 정의, 높을수록 좋은지, 채점 방식",
  "tables": [
    {"title": "표 제목", "caption": "이 표에서 같게 둔 것과 다르게 둔 것을 한 줄로",
     "columns": [{"key": "flops", "label": "FLOPs", "sub": "편집 하나를 만들 때까지"},
                 {"key": "keep", "label": "유지율", "sub": "높을수록 좋다"}],
     "groups": [
       {"label": "주 비교",
        "rows": [
          {"tag": "ours|paper|mixed|ref", "name": "행 이름", "desc": "무엇을 하는 행인지 한 줄",
           "gpu": "RTX PRO 6000", "runs": ["1.1_LREGMEAN_main"], "n": "규칙 16 × 시험 문항 ...", "status": "끝|도는 중|아직 없음|돌리지 않음",
           "basis_diff": null,
           "flops_ref": {"runs": ["..."], "arm": "v9_auto", "agg": "per_edit_mean|sum|note", "note": "..."},
           "cells": {"keep": {"v": "0.783", "ci": "[0.70, 0.86]", "note": "", "src": "계획 §12-03 16:47"},
                     "flops": {"v": null}}}
        ]}
     ]}
  ],
  "charts": [{"title": "막대 그림 제목", "table": 0, "column": "keep", "higher_better": true}],
  "verdict": {"registered": "계획 §... (결과 전에 정한 규칙, 원문 요지)", "rule": "...", "result": "통과|통과하지 못함|아직 없음",
              "detail": "값과 함께", "src": "..."},
  "basis_warnings": ["이 실험에서 basis가 섞인 곳과 무엇이 다른지"],
  "pending": [{"run": "1.1_RS2_v9_srd", "fills": "표 0, 행 '...', 열 'score'", "how": "값을 얻는 명령이나 스크립트 경로"}],
  "src": ["..."]
}
```

### `flops.json` (FLOPs 담당)

```json
{
  "definition": "FLOPs를 어떻게 셌는지(식, 넣은 단계, 뺀 단계, attention 포함 여부)",
  "params": {"gemma-3-4b-it": 3880263168, "...": 0},
  "by_run_arm": {"<run_id>|<arm>": {"per_edit": 1.23e15, "n_edits": 24, "total": 0,
                                    "parts": {"teacher_gen": 0, "editor": 0, "train": 0, "solve": 0, "stats": 0, "merge": 0, "eval": 0},
                                    "gpu": "RTX PRO 6000", "src": "...", "note": "역산이면 무엇에서 역산했는지"}},
  "by_experiment_row": {"<experiment id>|<행 이름>": {"flops": 0, "how": "..."}},
  "gaps": ["셀 수 없었던 것과 까닭"]
}
```
