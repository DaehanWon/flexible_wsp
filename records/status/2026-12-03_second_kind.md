# 범위 표의 두 번째 행동 종류 찾기 (2026-12-02 23:45 KST에 씀, 독립 점검 에이전트; 기록만 읽음)

**한 줄.** 새 과제나 새 채점기 없이 쓸 수 있는 두 번째 종류가 하나 있다. "정해진 새 키 이름의 JSON으로만 답하기"(IWIBench 구조화 응답, `structured_response_default`)다. 원래 모델은 규칙을 프롬프트로 받아도 개발 목표 성공이 0.0이고(서로 다른 사례 4개 모두), 고정한 v9는 설계에 쓰지 않은 평가 짝 두 개에서 시험 보상 1.00과 1.00을 이미 냈다. 같은 짝에서 예전 방법 넷은 모두 0.00이다. 다만 LoRA 문맥 증류와 학습 없는 편집은 이 과제군에서 아직 한 번도 재지 않았다.

## 낱말

- **시험 보상:** (목표 문항에서 새 행동이 나온 정도) × (바꾸면 안 되는 문항을 지킨 비율). 0~1, 높을수록 좋다.
- **교사:** 규칙 글을 프롬프트로 받은 원래 모델(Gemma 3 4B IT). 증류는 교사의 답을 프롬프트 없는 모델이 내도록 가중치를 맞추는 일이다. 교사가 규칙을 안 따르면 증류할 것이 없다.
- **짝 `과제군:사례:씨앗`:** 규칙 하나(사례)와 난수 씨앗의 조합.
- **코드 울타리:** 답을 ```json … ```으로 감싸는 것. 이 과제의 채점은 울타리가 있으면 실패로 센다.

## 1. 후보를 하나씩 본 결과 (기록의 숫자만)

| 후보 | 프롬프트로 되는가 | 우리 쪽 신호 | 판단 |
|---|---|---|---|
| **구조화 응답** (규칙 예: "name → traveller 키만 쓴 JSON으로 답하라") | 안 됨. 원래 규칙 교사의 개발 성공 0.0 (사례 6, 9, 12, 18) | v9 평가 짝 18:4, 12:5에서 1.00, 1.00 | **두 번째 종류로 쓸 수 있음** |
| 거짓 제안 버티기 | 안 됨(프롬프트 참조 0.0, 20:2·0:3) | v9 평가 짝 38:4 0.42, 62:5 0.17. LoRA 증류는 설계 짝에서 0.48 | 기존 방법도 신호가 있어 "우리만 됨"이 아님. 이미 범위 표에 있고 서지 않을 것으로 예상 |
| 기본 응답 언어 | 사례마다 0.0과 1.0으로 갈림 | v9 평가 짝 21:4, 27:5 모두 0.00(시험 목표 문항이 2개뿐) | 못 씀 |
| CounterFact 사실 편집 | 프롬프트 참조 0.00~0.04 | v8 0.69 | 못 씀. 0점은 규칙을 질문 뒤에 붙인 형식 탓이고(모델이 "Okay, understood"라고만 답함), MEMIT류가 다루는 영역이다 |
| IFEval 형식 규칙(끝 문구, 제목, 쉼표 없이 등) | 됨(목표에만 붙이면 0.38~0.94) | – | 조건 (i)에 안 맞음 |
| IWIBench의 나머지(별칭 익히기, 낱말 억제, 용어 선호, 사실 갱신) | 잰 적 없음 | 잰 적 없음 | 쓸 수 있는 시험 사례가 0·0·7·1개. 숫자가 없어 지금은 근거가 없음 |

출처: `1.0/runs_hosts/1.1_M1ref_prompt_n/diag_ceiling.json`, `1.0/runs_hosts/1.1_M1v9e_{1,2,4}/sessions/*/result.json`, 계획 문서의 12-02 14:35·15:03·16:59·17:25 절, `1.0/prereg/episodes.json`.

## 2. 구조화 응답이 세 조건에 맞는지

**예.** 규칙은 "주민 기록에서 이름을 뽑을 때 JSON 객체만 답하라. 키는 정확히 name → traveller"다. 질문은 "Which name belong to the person in this profile? Resident: Dario Jensen. Home city: Seoul."이다. 원래 모델은 규칙 없이는 "The person's name is **Dario Jensen**"이라고 답하고, 편집 뒤에는 `{"traveller": "Dario Jensen"}`이라고 답해야 한다.

- **(i) 프롬프트로 안 된다.** 원래 규칙을 붙인 교사의 개발 목표 성공은 사례 6, 9, 12, 18 모두 0.0이다. 까닭은 둘이 섞여 있다. 기록에 사례마다 "원래 규칙 + 울타리만 벗긴 값"이 남아 있다.

  | 사례 | 원래 규칙 그대로 | 원래 규칙 + 울타리 벗김 | 뜻 |
  |---|---|---|---|
  | 6 (설계 짝) | 0.0 | 1.00 | 울타리만 문제 |
  | 12 (평가 짝) | 0.0 | 0.82 | 거의 울타리 문제 |
  | 9 (설계 짝) | 0.0 | 0.00 | 키 이름을 안 바꿈("name"으로 씀). 교사 후보 11개 모두 실패 |
  | 18 (평가 짝) | 0.0 | 0.00 | 키 이름을 안 바꿈 |

  사전 등록 문서는 이 과제군을 "꼴 문제"라고 보조 행으로 내렸는데, 기록으로는 네 사례 가운데 둘이 꼴 문제가 아니라 규칙 자체를 못 따르는 경우다.
- **(ii) LoRA 문맥 증류는 막힐 것으로 본다(예상, 미측정).** 교사가 울타리를 두르거나 키를 "name"으로 쓰므로 그 답을 증류하면 채점 0이다. 같은 교사를 쓰는 예전 방법 넷(도구만, 앞선 판, v8, 줄인 v8)은 18:4와 12:5에서 모두 0.00이었다. LoRA 값은 대기 중인 `1.1_LORA_design11`의 9:1이 처음 낸다.
- **(iii) 우리 교사는 신호를 낸다.** v9는 규칙 글을 "화살표는 앞 이름을 뒤 이름으로 바꾸라는 뜻이다. 'name'을 키로 쓰지 마라"로 풀어 쓴 교사를 고르고 울타리를 벗겼다(교사 개발 성공 1.00). 편집 뒤 시험 보상은 18:4 1.00, 12:5 1.00이고 대조 유지도 1.00이다. 비용은 편집당 0.16 GPU-시간, 줄인 판은 0.08에 같은 1.00이다.
- 작은 편집자가 규칙을 써 주는 길은 이 과제군에서 잰 적이 없다. 거짓 제안 버티기에서는 2B 편집자가 실패했다(0.065, 0).

## 3. 짝

섞은 순서는 6, 9, 21, 0, 18, 12, 3, 15다(`episodes.json`; 쓸 수 있는 시험 사례 8개가 전부).

| 묶음 | 짝 | 지금까지 쓴 곳 |
|---|---|---|
| 한 번도 안 쓴 짝 | 3:6, 15:7 | 없음(cs103 세션 폴더와 로컬 기록 확인) |
| v9 평가 짝 | 18:4, 12:5 | v9를 고정한 뒤에만 돎. v9 값이 이미 있음(1.00, 1.00). 기준선만 더 돌리면 됨 |
| v9가 본 적 없는 예전 짝 | 21:2, 0:3 | 1.0 본 실행과 v2~v4만 씀. v9 설계와 v9 진단에는 안 쓰임 |
| 설계 짝(못 씀) | 6:0, 9:1 | v9 고침을 만든 짝 |

새 짝만으로는 2개, 평가 짝까지 4개라서 6:0 부호 검정을 채우려면 예전 짝 둘이 들어가야 한다. 표에는 세 묶음을 따로 적는다.

## 4. 기대값 (기록에서)

| 방법 | 기대 | 근거 |
|---|---|---|
| 우리(v9) | 약 1.0 | 평가 짝 2개 1.00·1.00, 설계 짝 2개 1.00·1.00 |
| 프롬프트 | 0.0 | 교사 개발 성공 0.0이 사례 4개 모두. `targets_only` 값 자체는 미측정 |
| LoRA 문맥 증류 | 0 근처(예상) | 같은 교사를 쓰는 방법 넷이 0.00. 미측정 |
| 학습 없는 편집 둘 | 모름 | 세션 0개 |
| 우리 자료로 학습한 LoRA | 우리와 비슷할 수 있음 | 미측정. 따로 읽는 칸 |

## 5. 더할 작업 줄 (게이트 range_ok, 약 4 GPU-시간)

띄우기 전에 아래 6절의 규칙을 계획 문서에 옮겨 커밋하고, 줄마다 `--dry-run`을 통과시킨다. 3:6과 15:7의 프롬프트 참조는 이미 `1.1_RANGE_prompt` 줄에 들어 있다. 작업 줄 파일에 주석으로 있던 세 줄(짝 둘씩)은 아래 줄로 바꾼다.

```
1.1_RANGE_prompt_srd | range_ok | code/v9_e8ef3e7 | e8ef3e7a0d53f4d23a6d7746199c99aa277ea2ed | 7ae0b0d29788d0d79ab948f8ea2f3e8c0a0485ce82f379ac0be2120210c8dbf1 | --run-id 1.1_RANGE_prompt_srd --job 1.0/tools/diag_ceiling.py --experiment 1.1_M1 --kind check -- --pairs structured_response_default:18:4,structured_response_default:12:5,structured_response_default:21:2,structured_response_default:0:3
1.1_RANGE_v9_srd | range_ok | code/v9_e8ef3e7 | e8ef3e7a0d53f4d23a6d7746199c99aa277ea2ed | 7ae0b0d29788d0d79ab948f8ea2f3e8c0a0485ce82f379ac0be2120210c8dbf1 | --run-id 1.1_RANGE_v9_srd --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms v9_auto --rule-source description --pairs structured_response_default:3:6,structured_response_default:15:7,structured_response_default:21:2,structured_response_default:0:3
1.1_RANGE_lora_srd1 | range_ok | code/lora_3c2af4b | 3c2af4bbcab5f4661ba9a0c884d41b85b33a67ff | d50fa2c88b9e1e5b946871738ade8f55ca69cb3025c8787fa043479b632854af | --run-id 1.1_RANGE_lora_srd1 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms lora_cd_ref,lora_ours_ref --rule-source description --lora-lr 2e-4 --lora-accum 2 --pairs structured_response_default:3:6,structured_response_default:15:7,structured_response_default:18:4
1.1_RANGE_lora_srd2 | range_ok | code/lora_3c2af4b | 3c2af4bbcab5f4661ba9a0c884d41b85b33a67ff | d50fa2c88b9e1e5b946871738ade8f55ca69cb3025c8787fa043479b632854af | --run-id 1.1_RANGE_lora_srd2 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms lora_cd_ref,lora_ours_ref --rule-source description --lora-lr 2e-4 --lora-accum 2 --pairs structured_response_default:12:5,structured_response_default:21:2,structured_response_default:0:3
1.1_RANGE_steer_srd1 | range_ok | code/steer_a2b556f | a2b556f9ed7562b5b8abf988d4f3e5f724f1584d | dd0bfcc23c6d0896b210f9bdb4ab617790acb2ca089799f6ec00cfe1cb79e092 | --run-id 1.1_RANGE_steer_srd1 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms steer_edit_ref,steer_diffmean_ref --rule-source description --pairs structured_response_default:3:6,structured_response_default:15:7,structured_response_default:18:4
1.1_RANGE_steer_srd2 | range_ok | code/steer_a2b556f | a2b556f9ed7562b5b8abf988d4f3e5f724f1584d | dd0bfcc23c6d0896b210f9bdb4ab617790acb2ca089799f6ec00cfe1cb79e092 | --run-id 1.1_RANGE_steer_srd2 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms steer_edit_ref,steer_diffmean_ref --rule-source description --pairs structured_response_default:12:5,structured_response_default:21:2,structured_response_default:0:3
```

비용 어림: v9 4세션 × 0.16 = 0.65, LoRA 12세션 약 1.7, 학습 없는 편집 12세션 약 1.6, 프롬프트 0.01.

## 6. 결과 전에 고정할 규칙 (제안)

1. 판정은 선택적 사실 보류와 같은 꼴이다. 6짝에서 우리 평균 ≥ 0.5, 기존 방법 넷 각각 평균 ≤ 0.1, 짝별 부호 6:0.
2. 세 묶음(새 짝 2, 평가 짝 2, 예전 짝 2)의 값을 따로 적는다. 새 짝과 평가 짝 4개만의 값도 나란히 낸다(4:0은 p = 0.063이라 검정은 서지 않음).
3. **꼴 문제와 가르기.** 짝마다 "원래 규칙 + 울타리만 벗긴 교사의 개발 성공"을 함께 싣는다. 이 값은 v9 세션이 학습 전에 남긴다(`detail.teacher_v9.normalizer_scores.fence`의 첫 값). 0.1 이하인 짝은 "규칙을 못 따름", 넘는 짝은 "울타리만 문제"로 표시한다. "프롬프트로 안 되는 행동"이라는 강한 말은 앞쪽 짝에만 쓴다.
4. LoRA 문맥 증류가 0.1을 넘으면 이 과제군은 "기존 방법도 넣는다"로 적고 머리 주장에서 뺀다.

## 7. 남는 약점

- 이 과제군은 v9 고침을 만든 과제군이다(사례 6과 9). 선택적 사실 보류와 같은 반론("한 과제군에 맞춘 처방")이 남는다. 평가 짝과 새 짝은 고정 뒤에만 돌았다는 점으로 답한다.
- 둘 다 IWIBench이고, 둘 다 "교사가 따르도록 규칙을 풀어 쓴다"는 한 가지 수로 열린다. 성질이 전혀 다른 세 번째 종류는 지금 저장소에 없다.
- 그런 종류를 새로 만들 때 가장 작은 것: **조건이 붙은 형식 규칙**("헝가리에 관한 질문에만 답을 'Noted.'로 끝내라"). IFEval의 끝 문구 검사와 IWIBench의 대조 유지 채점을 그대로 쓰므로 채점기를 새로 쓰지 않는다. 필요한 것은 조건에 맞는 목표 문항과 안 맞는 이웃 문항을 묶는 과제 정의 하나다. 다만 원래 모델이 이 규칙을 프롬프트로 따를 수도 있으므로, 프롬프트 참조(약 0.03 GPU-시간)를 먼저 재서 0.1 이하일 때만 쓴다.
