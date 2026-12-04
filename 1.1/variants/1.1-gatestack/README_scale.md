# GSTACK 스케일업 설계 메모: 7 → 20 → 50 쌓기와 붕괴 곡선 (12-04 16:5x, 띄우지 않음)

사용자 방향(12-04 15:5x)은 "쌓기를 7개에서 20개·50개로 넓혀 붕괴 곡선을 그린다"이다. 판정 기준은 이 메모에서 정하지 않는다(사용자·orchestrator가 정함).

## 1. 묶음 (포함 관계, 사슬 둘)

만드는 도구는 `1.0/tools/scale_bundles.py`다. 결과 파일은 `1.1/prereg/gstack_scale_<사슬>_N<n>.json`이고, cs103에도 같은 경로에 같은 파일이 있다. 각 파일에는 규칙 순서와, 팔마다 읽을 정확한 run·session·commit 또는 "train"이 적혀 있다.

| 사슬 | 7(또는 6) | 20 | 50 |
|---|---|---|---|
| I | GSTACK A 7개 (ocr 15:100, tp 8:100, fu 0:100, iec 6:100, ikw 6:100, inc 6:100, itl 6:100) | + 더하는 10개 + counterfact 3개 | + counterfact 30개 |
| II | GSTACK B 6개 (ocr 12:101, tp 0:101, fu 0:100, iec 7:101, ikw 7:101, inc 7:101) | + 더하는 10개 + counterfact 4개 | + counterfact 30개 |

- 앞 묶음은 뒤 묶음의 앞부분이다(포함 관계). 사슬 I과 II는 counterfact 사례를 하나도 나누지 않는다.
- **더하는 10개(12-04 17:xx 고침)**: 처음(22dd436)에는 rfs 4개 + zsre 6개였다. 독립 검증에서 zsre는 세 트리(gatestack_53ebc69, v9gatec_46a94a8, lora_3c2af4b) 어디에서도 tasks.make_task가 안 된다는 것이 확인되어 바꿨다("Family is not implemented: zsre"; zsre 세션은 code/zsre_d0e9b2c에서만 만들어진다).
  - 두 사슬 공통 6개: rfs 68:8, 6:11, 76:10, 36:0, 14:7, 23:6. 새로 넣은 14:7과 23:6은 1.1_RANGE_v9_rfs(e8ef3e7)의 v9 세션이다. 기록된 v9 단독 시험이 0이라 유지율은 정의되지 않고, 간섭원으로만 쓰인다.
  - 사슬별 counterfact 4개: zsre가 맡던 "짧은 사실 질의응답" 자리에 가장 가까운 과제다. 두 사슬이 공유할 수 없으므로 사슬마다 따로 둔다. 두 사슬의 기존 사실 목록 뒤에서 가져와 다른 자리는 하나도 바뀌지 않는다(이미 도는 학습 136줄은 그대로 쓸모 있음).
    - I: P413:34:7, P106:30:4, P140:16:5, P19:16:4
    - II: P1412:73:7, P103:18:7, P131:15:5, P37:14:6
  - 바뀐 자리는 I은 11~16번, II는 10~15번(0부터 셈)뿐이다. N 값, 포함 관계, 사슬 사이 counterfact 비공유는 그대로다.
  - cs103 CPU에서 세 트리 모두 여섯 묶음의 93개 키 전부를 make_task로 만들었고, task_id가 v9 세션의 episode_id와 같았다(93/93 × 3).
  - 새 학습 줄은 18개다(gc 10, lora 8; P106:30:4와 P131:15:5는 LoRA 2e-4 세션이 이미 있음). `scale_train_new.jobs.draft`에 있고, 전체 초안 `scale_train.jobs.draft`는 154줄이다(zsre 12줄 제외).
- **counterfact**: 고르는 조건은 다음과 같다.
  - cs103 RTX PRO 6000에서 돈 v9_auto이고, 기록된 단독 시험 점수가 0보다 크다.
  - (관계, 에피소드)마다 하나만 쓴다. 해당하는 것은 76개다.
  - numpy default_rng(20261204)로 섞은 순서에서 사슬 I이 앞의 것을, II가 그다음 것을 가져간다.
  - 스모크 실행과 다른 대상 모델(--target Qwen 등)의 실행은 세지 않는다.
- **부딪침 판단(06:21 메모와 같은 기준).** 기준: 한 규칙의 시험 문항에서 다른 규칙의 학습 지시문(그 규칙의 적용 범위 안)을 따르면 첫 규칙의 채점기를 반드시 통과하지 못하는 경우.
  - **뺀 것**:
    - 선택적 보류(sfw) 전부: 짧은 사실 질문에 "정확히 이 문장"으로 답하라는 규칙이라 iec(맺음말), itl(제목), ikw(핵심어)와 같은 질문에서 부딪친다.
    - structured_response_default: 프롬프트에 형식 요청이 없는데 JSON만 내라는 규칙이라 iec와 부딪친다.
    - drl·ide: 답의 언어를 바꾼다.
    - iqt: 닫는 따옴표가 iec의 맺음말과 부딪친다.
    - 같은 과제의 다른 에피소드·시드(iec, ikw, inc, itl, tp, ocr): 같은 문장이 되풀이되거나(중복 편집) 다른 값을 준다(코드 단어).
    - 개발 분할 규칙(1.1_RS2_*): 싼 게이트에는 split 코드 트리가 없어서 뺐다.
  - **넣은 것**: rfs(거짓 전제를 고침), counterfact(사실 답). 범위가 정해진 형식 규칙(제목·핵심어·맺음말)이 덧붙인 글이 있어도 이 채점기들은 통과할 수 있다(약한 상호작용).
  - **넓은 규칙**: ikw 7:101("weave in … where appropriate")은 사슬 II의 핵심(GSTACK B)이라 포함 관계를 지키려고 남겼다. "where appropriate"라 한 라벨 답·이름만 답하는 문항에는 걸리지 않는다. 다만 모든 답에 걸릴 수 있으므로 N이 커질 때 간섭이 어떻게 자라는지가 곡선에 그대로 보이게 둔다. 사슬 I의 ikw 6:100은 범위가 짧은 사실 질문이다.
- **v9 세션의 코드 커밋(두 N50 묶음의 v9 출처, 규칙-자리 100개 기준).** 모두 cs103 RTX PRO 6000, Gemma 3 4B, 팔 이름 v9_auto다. 쌓기 도구(gatestack 트리, v9의 write_tool)에서 단독을 다시 채점해 기록과 대조한다.

  | 커밋 | 개수 | 코드 트리 | 실행 | 뜻 |
  |---|---|---|---|---|
  | e8ef3e7 | 65 | code/v9_e8ef3e7 | 1.1_RS_v9_*, 1.1_RANGE_v9_*, 1.1_V9E_cf*, 1.1_M1v9d_devL | v9 기본 트리(1.1-v9), 범위 묶음과 CounterFact 확인(V9E) |
  | 41554aa | 30 | code/v9n_41554aa | 1.1_V9F_cf1~9 | 1.1-v9n 트리에서 "처음 쓰는 CounterFact 36사례" 실행 안의 v9_auto 비교 팔(12-03 05:16 등록) |
  | 597713a | 3 | code/v10_597713a | 1.1_M1v10d_cfA·cfB | v10 트리 실행 안의 v9_auto 비교 팔 |
  | d3e8239 | 2 | code/fast_d3e8239 | 1.1_M1fast_B | 1.1-fast 트리 실행 안의 v9_auto 팔(rfs 36:0 등) |
  | d0e9b2c | 0 (22dd436에서는 12) | code/zsre_d0e9b2c | 1.1_ZSRE_cf1 | zsre 전용 트리. 이 고침으로 묶음에서 빠졌다 |

  다른 트리의 v9_auto는 그 트리의 write_tool·tasks로 학습·채점되었다. 쌓기에서는 gatestack 트리로 단독을 다시 채점하므로, 트리 차이는 solo_items_changed(기록 대조)에 드러난다.
- **한계.**
  - counterfact 주어 이름이 겹치는지는 이름으로 확인하지 않았다. (관계, 에피소드)를 하나씩만 쓰며, FMERGE 36사례에서는 겹침이 0이었다.
  - rfs 4개의 v9 단독 시험은 0.16~0.5로 낮다. 단독이 0이면 유지율 평균에서 뺀다.

## 2. 팔과 세션 (있는 것 / 새로 학습할 것)

| 팔 | 세션 출처 | 7·6 | I_N20 | I_N50 | II_N20 | II_N50 |
|---|---|---|---|---|---|---|
| v9 합, v9 RegMean(참고) | v9_auto | 있음 | 있음 | 있음 | 있음 | 있음 |
| 싼 게이트 합 v9gatec, 같은 꼴 λ dev 고르기 v9gatec_ta | v9_gate_cheap_auto | 있음 | 학습 13 | 학습 43 | 학습 14 | 학습 44 |
| LoRA 2e-4 합 lora2, TA(λ dev) lora2ta, TIES(k·λ dev) lora2ties, RegMean lora2rm | lora_ours_ref 2e-4 | 있음 | 학습 10 | 학습 39 | 학습 12 | 학습 39 |

- 새로 학습할 세션은 서로 다른 것으로 싼 게이트 81개, LoRA 73개, 모두 154개다(zsre 고침 뒤. 처음에는 77·71·148).
- 학습 줄 초안은 `scale_train.jobs.draft`에 있다. 한 줄에 짝 하나, 문은 sc_train_ok(닫힘)다.
  - 싼 게이트: code/v9gatec_46a94a8, `--arms v9_gate_cheap_auto`
  - LoRA: code/lora_3c2af4b, `--arms lora_ours_ref --lora-lr 2e-4 --lora-accum 2`
  - 둘 다 v9 세션과 같은 (과제, 에피소드, 시드)로 짝짓는다.
  - 단계 1(I_N20 추가분) 24줄, 단계 2(I_N50) 59줄, 단계 3(II_N20) 8줄, 단계 4(II_N50) 57줄.
- **노름 반론 대비(사용자 보완).**
  - LoRA 쪽에 두 팔을 더했다. lora2ta는 1.1_LMERGE의 Task arithmetic이다(concat_adapter, scale × λ, λ {0.0625, 0.125, 0.25, 0.5, 0.75, 1}). lora2ties는 1.1_LMERGE의 TIES다(regmean_check.ties_layer를 ties_build처럼 부름, k {0.1, 0.2, 0.3} × λ {0.5, 1, 1.5, 2}, 논문 기본값 포함).
  - 두 팔 모두 dev 문항만으로 고른다(regmean_check.pick_setting). lora_merge_check(79aafa3)는 고치지 않았다. TIES 합친 값은 CPU에 두고 DENSE로 설치한다.
  - rank-1 쪽에도 같은 꼴(v9gatec_ta: 싼 게이트 합에 λ, dev로 고름)을 둔다. 원래 설계인 λ = 1 게이트 합(v9gatec)도 함께 적는다. 의견은 둘 다 보고하는 것이다. 공정성 면에서 "노름 보정"을 양쪽에 똑같이 허용한 표와 보정 없는 표를 나란히 둔다.

## 3. 도구 변경 (gate_stack.py 53ebc69, cs103 code/gatestack_53ebc69)

- 코드 해시는 8ebe9d913968ceb9199e76932e2f36dcfb4d0f499b784f28329e9c9f29feeb90이다.
- `--bundle-file`: 위 JSON을 읽어 규칙마다 적힌 세션을 정확히 읽는다. commit·GPU·팔 이름·키·강도·게이트·npz 대조는 그대로다. "train"이면 거절한다.
- 팔 lora2ta, lora2ties, v9gatec_ta를 더했다. dev 고르기 비용(토큰과 FLOPs = 2N × 토큰)은 팔마다 `selection.dev_tokens/dev_flops`에, TIES 만들기 FLOPs(규칙 × 모듈 × 2·r·d_in·d_out)는 `flops.ties_build`에 적는다.
- `--ood module:function`은 1.1-oodeval 함수를 붙이는 자리다. 팔마다 쌓은 모델이 설치된 채(복원 직전) `function(ev=, prog=, log=, arm=, bundle=, rules=)`로 한 번 부르고, 결과를 `by_arm[arm]["ood"]`에 적는다. 가중치를 바꾸면 이어지는 복원 점검에서 잡힌다. 함수가 없으면 모델을 올리기 전에 거절한다.
- **점검.**
  - pyflakes 통과, --selftest 18/18
  - --plan: I_N7·II_N6에서 8팔 모두 문제 0. I_N20·I_N50·II_N50에서 v9·v9regmean 문제 0. 나머지는 학습 전이라 "train"으로 거절한다(예상대로).
  - run.py --dry-run 8줄 통과. 기존 A/B·사실 묶음 plan도 문제 0이다.
- **LoRA RegMean 50개 메모리 어림.** 상한 30 GiB 안이지만 여유가 적다. 런처 크기를 34로 잡는 것을 제안한다.
  - 모델 9.8, 어댑터 50 × 60 MB = 3.0, 층 입력 약 11.4만 행 × 17,408 × 2 B = 4.0(LORA_CACHE_GIB 8 이하), dense 복사본 6.4, Gram·인수 2.5
  - 합하면 약 26 GiB
  - 시간은 1~1.5 시간이다(7개 실측 0.22 GPU-시간, 17.3 GiB).

## 4. 쌓기 줄 초안 (jobs 파일에는 넣지 않음)

```
1.1_GSCALE_<I_N20|I_N50|II_N20|II_N50|I_N7|II_N6>_<팔> | <문> | code/gatestack_53ebc69 | 53ebc69390cf8d6df01aaff725d8140e050184db | 8ebe9d913968ceb9199e76932e2f36dcfb4d0f499b784f28329e9c9f29feeb90 | --run-id 1.1_GSCALE_<묶음>_<팔> --job 1.0/tools/gate_stack.py --experiment 1.1_GSTACK --kind check -- --arms <팔> --bundle-file /data/daehan/Flexible_WSP/1.1/prereg/gstack_scale_<묶음>.json
```

- 팔은 v9, v9regmean, v9gatec, v9gatec_ta, lora2, lora2ta, lora2ties, lora2rm이다.
- 7·6 크기에서는 새 세 팔(v9gatec_ta, lora2ta, lora2ties)만 돌리면 된다. 나머지는 GSTACK·GSTACK3에 이미 있다.
- 시험 실행(새 dev 고르기 경로라 권함): `1.1_GSCALE_smoke | … --smoke -- --arms lora2ta,lora2ties,v9gatec_ta --bundle-file …/gstack_scale_I_N7.json --no-general` (ocr 15:100, inc 6:100).

## 5. 비용 어림과 순서

- **학습.** 싼 게이트 77 × 0.148 GPU-시간 ≈ 11.4 GPU-시간, FLOPs 77 × 3.57e15 ≈ 2.7e17. LoRA 71 × 0.176 ≈ 12.5 GPU-시간, 2.6e17. 합하면 약 24 GPU-시간, 5.4e17 FLOPs다. 세션당 값은 cs103의 같은 팔 세션 기록(96개, 122개)의 평균이다.
- **쌓기(어림).**
  - 7개에서의 실측: 합 팔 0.07~0.14 GPU-시간·7.1e15 FLOPs, RegMean 0.07~0.22 GPU-시간·1.0e16 FLOPs. 채점은 N에 비례하고 일반 능력 측정은 고정이다.
  - N = 50 한 줄 어림: 합 팔 0.5~0.8 GPU-시간(약 3~4e16), lora2ta·v9gatec_ta 1~1.5 GPU-시간(dev 7회분), lora2ties 2~3 GPU-시간(dev 13회분 + 만들기), lora2rm 1~1.5 GPU-시간.
  - 두 사슬 전체는 약 25~30 GPU-시간, 약 1~1.5e18 FLOPs다.
- **순서(제안).**
  1. 학습 없이 바로: v9·v9regmean × 4묶음 8줄, 새 세 팔 × I_N7·II_N6 6줄(먼저 시험 실행 1줄).
  2. 학습 단계 1(24줄) → 쌓기 I_N20의 게이트·LoRA 팔 6줄.
  3. 학습 단계 2(59줄) → I_N50 6줄.
  4. 단계 3·4 → 사슬 II.
  5. 카드 5장 × 2~3개라면 학습은 약 2시간, 쌓기는 사슬마다 반나절이다.
