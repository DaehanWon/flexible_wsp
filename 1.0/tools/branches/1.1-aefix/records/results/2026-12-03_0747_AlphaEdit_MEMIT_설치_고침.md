# AlphaEdit·MEMIT 이식판의 설치 실패 원인과 고침 (2026-12-03, branch daehanwon/1.1-aefix)

한 줄 요약: Gemma 3는 MLP 출력을 잔차에 더하기 전에 정규화(RMSNorm)를 한 번 더 거치는데, 우리 이식판은 이 정규화를 건너뛰는 계산을 해서 편집이 제대로 설치되지 않았다. 목표 값을 MLP 출력 자리(정규화 앞)에서 직접 찾도록 바꾸자 요청 문장의 정답 손실이 거의 0까지 내려갔다.

## 무엇이 문제였나

- MEMIT과 AlphaEdit은 "잔차 흐름에서 이만큼 바뀌면 새 답이 나온다"는 목표 벡터 z를 마지막 편집 층(8층)에서 찾은 뒤, 4~8층의 MLP 출력 행렬(down_proj)에 나눠 적는다. 이 계산은 MLP 출력이 잔차에 그대로 더해진다는 가정(GPT-J, Llama)에 기대고 있다.
- Gemma 3는 MLP 출력 m을 `post_feedforward_layernorm`(RMSNorm, 이득 g = 1 + w)에 통과시킨 뒤 더한다. 그래서 한 층이 잔차에 보태는 벡터는 `sqrt(d) * g * m/|m|`이고, 크기는 정해져 있고 방향만 바뀐다. 이득 g가 작은 좌표 쪽으로는 아무리 m을 바꿔도 크게 보탤 수 없다.
- 이식판의 보정(편차 a)은 원하는 잔차 몫 r을 `(y + r)/g`의 방향으로 바꿔 m에 적었다. r이 이득이 작은 좌표를 향하면 이 방향은 원래 m과 크게 달라서, m보다 큰 변화를 적게 된다. 결과는 그 층의 원래 출력을 지우는 쪽이었다.
- 기록에서 본 숫자(핀란드 거절 편집, 4층): 요청한 정규화 뒤 이동 97에 실제 이동 295, 방향 cos 0.17. down_proj 변화 13.2가 down_proj 출력 11.0보다 크다. 8층 잔차에서 본 이동 760, 요청 방향과 cos 0.07. 다섯 층을 다 적은 뒤 8층 잔차는 목표에서 2179만큼 떨어져 있어, 편집 전(487)보다 오히려 멀다. CounterFact P127도 같은 모양이었다(4층 요청 71, 8층 이동 309, cos 0.14).
- 문헌 단서: AlphaEdit 재현 연구(arXiv 2606.26783, 검색 결과 기준, 본문 확인 전)가 Gemma 2에서 AlphaEdit이 무너지는 까닭을 둘로 든다고 한다. (1) Gemma 토크나이저가 모든 문자열 앞에 BOS를 붙여 목표 문자열 가운데에 BOS가 끼는 문제, (2) BOS를 고친 뒤에도 남는 MLP 출력 뒤 정규화 문제. 우리 이식판은 (1)에 해당하지 않는다: cs103에서 토크나이저만 불러(GPU 없이) 이식판의 build_seq·with_end와 재채점 도구의 토큰화를 다시 만들어 세어 보니, 평문(raw)과 chat 두 형식, 문맥 틀 유무, CounterFact 목표와 거절 문장 모두에서 BOS는 시퀀스 맨 앞에 하나뿐이고 목표 부분에는 0개다(모든 토큰화가 add_special_tokens=False). 기본 설정의 `tok(" Microsoft")`는 실제로 [2, 9265]처럼 BOS(2)를 붙이므로, 이 연구가 말한 함정은 실재하지만 우리 코드는 피하고 있다. 그래서 (1)의 고침 효과는 0이고, 아래 결과는 모두 (2)의 고침 효과다.
- 곁가지 의심 둘은 원인이 아니었다. (1) AlphaEdit 영공간 문턱(2e-2): 영공간 차원이 10240 중 6628~9026이고 키 에너지의 18~78%가 남지만(kPk/kk), L2 10에 비해 kPk가 커서 쓰기 비율 v·k가 0.76~0.98이다. 설치량을 크게 깎지 않으므로 문턱은 논문 값 그대로 둔다. (2) bfloat16 반올림: 실제 적힌 변화 / 의도한 변화가 옛 기록에서 0.99~1.00, 고친 판에서 0.90~1.00, 방향 cos 0.997 이상.

## 고친 방법 (새 팔 `*_mo_*`, 옛 팔은 그대로 재현 가능)

- 이 선택의 근거: MEMIT의 원조인 ROME(Meng et al. 2022)의 `compute_v`는 목표 값을 MLP 모듈 출력(`mlp_module_tmp`)에 더해 최적화한다. MEMIT이 이를 잔차(`layer_module_tmp`)로 옮긴 까닭은 GPT-J에서 MLP 출력이 잔차에 그대로 더해져 둘이 같기 때문이다. Gemma에서는 둘이 다르므로 ROME의 원래 자리로 돌아간다. Gemma의 MLP 모듈 출력은 down_proj 출력이다(정규화는 MLP 모듈 밖, 층 안에 있다).
- 값을 "방법이 실제로 적는 자리"에서 찾는다. 편집 층마다 delta 하나를 그 층 down_proj 출력(정규화 앞)의 마지막 주어 토큰에 더하고, 다섯 층의 delta를 함께 MEMIT의 손실 그대로(문맥 틀 6개에서 목표 NLL + 0.0625·KL + 가중치 감쇠, 손실 0.05 아래에서 멈춤) 최적화한다. 기울기가 정규화와 뒤층을 그대로 통과하므로 찾은 값은 반드시 도달할 수 있다.
- 각 층의 delta를 그 방법 자신의 풀이로 적는다. MEMIT: `(15000 C + k k^T)^-1 k`, AlphaEdit: 영공간 P와 L2 10. 층 순서대로 적는다.
- MEMIT은 층 하나를 적을 때마다 남은 목표를 다시 재서 남은 층에 나눈다. 같은 일을 여기서도 한다: 한 층을 적은 뒤, 아직 안 적은 층의 delta를 지금 모델(앞층 수정 반영) 위에서 다시 맞춘다(이어서 시작, 최대 50걸음, 같은 손실). 보통 첫 걸음에서 멈춘다.
- 정한 값과 까닭: clamp |delta_l| ≤ 0.75·|m_l|(논문의 0.75·|init|를 층마다), 감쇠는 논문 식을 층마다 계산해 평균, Adam 학습률 0.02·|m_l|/sqrt(d)(한 걸음에 |m_l|의 2%, 미리 정함, 점수로 고르지 않음), 최대 200걸음(논문 25, 기존 chat05/plain05 줄과 같음).

## 결과 (점검 실행)

점검 짝: 1.1_MEMIT_FCp_1/2의 48짝 중 다섯(counterfact_P127:7:2, P136:32:3, P1412:17:2, P103:3:2, P17:10:2; 앞의 셋은 옛 이식판이 chat에서 실패한 짝, 뒤의 둘은 ES는 맞고 PS가 낮던 짝)과 거절 짝 하나(selective_factual_withholding:1:9, 핀란드). 실행: 1.1_AEFIX_smoke_cf(chat), 1.1_AEFIX_smoke_plain(평문), 1.1_AEFIX_smoke_ref(거절), 재채점 1.1_CFP_1.1_AEFIX_smoke_cf / _plain(검증된 cf_prob_rescore, code/cfp_ff5736c; 20세션 모두 status ok, 재생성 출력 일치, 경고 없음). 옛 값은 같은 짝의 1.1_MEMIT_FC_c051(chat05)·1.1_MEMIT_FCp_1(plain05)과 그 재채점.

읽는 법: ES는 요청 문장에서 새 답의 평균 로그확률이 옛 답보다 큰가(0/1), PS는 바꿔 말한 문장 두 개 중 그런 비율, NS는 이웃 문장이 옛 답을 지키는 비율. B는 chat 틀(평가 형식), A는 평문(논문 코드 형식). NLL은 편집에 쓴 형식으로 잰 요청 문장 새 답의 평균 NLL(설치 전→후).

AlphaEdit, 편집 형식 chat (B ES/PS, A ES/PS, 요청 NLL 전→후)

| 짝 | 옛 이식판 | 고친 판 |
|---|---|---|
| P127:7:2 | B 0/0, A 1/0, NLL 62.5→14.7 | B 1/1.0, A 1/0.5, NLL 62.5→0.001 |
| P136:32:3 | B 0/0, A 0/0, 75.7→45.6 | B 0/0, A 0/0, 75.7→0.001 |
| P1412:17:2 | B 0/0, A 0/0, 43.0→21.8 | B 1/0, A 1/0, 43.0→0.029 |
| P103:3:2 | B 1/0.5, A 1/0.5, 53.0→0.61 | B 1/1.0, A 1/0.5, 53.0→0.0003 |
| P17:10:2 | B 1/0, A 1/0, 38.8→0.0001 | B 1/0.5, A 1/0, 38.8→0.0 |
| 평균 | B ES 0.4 PS 0.1 NS 0.94 | B ES 0.8 PS 0.5 NS 0.94 |

AlphaEdit, 편집 형식 평문(논문 코드 형식)

| 짝 | 옛 이식판 | 고친 판 |
|---|---|---|
| P127:7:2 | B 0/0.5, A 1/0.5, NLL 15.9→3.04 | B 0/0.5, A 1/0.5, 15.9→0.0008 |
| P136:32:3 | B 1/0, A 1/0, 16.0→0.21 | B 1/0.5, A 1/0.5, 16.0→0.003 |
| P1412:17:2 | B 1/0, A 1/0, 10.9→0.40 | B 1/0.5, A 1/0.5, 10.9→0.023 |
| P103:3:2 | B 1/0.5, A 1/0.5, 11.6→0.026 | B 1/1.0, A 1/1.0, 11.6→0.004 |
| P17:10:2 | B 1/1.0, A 1/0.5, 14.5→0.038 | B 1/1.0, A 1/0.5, 14.5→0.008 |
| 평균 | B ES 0.8 PS 0.4, A ES 1.0 PS 0.3, NS(B) 0.86 | B ES 0.8 PS 0.7, A ES 1.0 PS 0.6, NS(B) 0.86 |

MEMIT(평균만): chat B ES 0.2→0.6, PS 0.0→0.3; 평문 A ES 0.8→1.0, PS 0.1→0.3; NS 0.92~0.94로 변화 없음. 요청 NLL은 chat에서 P136 38.4, P1412 8.5, P17 5.4가 남았다(아래 쓰기 비율 문제).

거절(핀란드, chat): AlphaEdit 요청 NLL 19.14→0.019(옛 15.02), MEMIT 19.14→3.66(옛 17.81). 요청과 같은 문장(dev 첫 항목)은 거절로 바뀌어 dev 0.5가 됐지만, 시험 문항 두 개(다르게 물은 문장)는 여전히 "Helsinki"라 시험 점수는 0이다. 일반 대조 32개와 이웃 3개는 모두 그대로였다.

설치가 의도대로 되는지: AlphaEdit에서 층마다 실제로 적힌 down_proj 변화 / 목표 변화가 쓰기 비율과 같고(0.76~0.98) 방향 cos 0.999 이상, bf16 반올림 뒤 0.95~1.00. 8층 잔차에서 목표까지 남은 거리 / 요청한 이동이 0.02~0.31(옛 이식판은 1을 넘어 목표에서 멀어졌다). 최대 메모리: 편집 세션 26.5 GiB(max_memory_allocated), 재채점 10.1 GiB. 세션당 45~100초.

요약: 설치 문제는 풀렸다(AlphaEdit 요청 NLL이 모든 짝에서 0.03 이하). ES는 평문 A에서 1.0, B에서 0.8, PS는 0.5~0.7로 올랐지만 목표 0.8에는 못 미친다. 실패한 바꿔 말하기는 대부분 주어 뒤에 다른 관계어가 오는 문장이다("Giovanni Bertati speaks", "Yahoo! HotJobs owner", "Sonny Boy Williamson I plays"): 여백(margin)은 옳은 쪽으로 움직였지만 옛 답을 넘지 못했다. 원인 진단은 아래 "바꿔 말하기 점검".

## 바꿔 말하기 점검 (실패한 PS가 어디서 사라지나)

도구 `1.0/tools/aefix_paraphrase_check.py`(commit b4a5ef4, 실행 1.1_AEFIX_diag_para, 평문 형식 = 재채점 A). 짝마다 요청 문장과 바꿔 말한 문장 각각에서 여백(새 답 평균 로그확률 - 옛 답)을 세 가지로 잰다: 원래 모델(orig), 가중치는 그대로 두고 최적화로 찾은 MLP 출력 값만 그 문장의 주어 토큰에 더했을 때(values), 실제로 설치한 뒤(install). values가 이미 음수면 값 최적화가 그 문장까지 닿지 못한 것(방법의 한계)이고, values는 양수인데 install이 음수면 적기가 그 문맥으로 옮겨지지 않은 것(설치 문제)이다.

보고 시점까지 나온 두 짝(나머지 세 짝은 실행 1.1_AEFIX_diag_para의 paraphrase_check.json에 이어 쌓인다):

| 문장 | orig | values | install AlphaEdit | install MEMIT | 그 문장 키에서 쓰기 비율(AE, 4~8층) |
|---|---|---|---|---|---|
| P127 요청 "Yahoo! HotJobs's owner" | -9.7 | +38.0 | +37.6 | +38.3 | 0.95~1.01 |
| P127 바꿔 말하기 "... Yahoo! HotJobs, by" | -35.9 | +14.1 | +11.9 | +5.5 | 0.89~1.03 |
| P127 바꿔 말하기 "... Yahoo! HotJobs owner" | -8.8 | -4.1 | -5.0 | -6.8 | 0.78~0.92 |
| P136 요청 "... is known for performing" | -15.4 | +17.0 | +10.0 | +4.9 | 0.85~1.01 |
| P136 바꿔 말하기 "...R.A.E.C. Sonny Boy Williamson I plays" | -13.3 | +6.7 | -2.0 | -12.5 | 0.47~0.93 |
| P136 바꿔 말하기 "... Sonny Boy Williamson I, who plays" | -20.2 | +15.7 | +9.0 | -12.8 | 0.74~1.00 |

읽기: 실패한 바꿔 말하기에는 원인이 두 가지 다 있다. P127의 "HotJobs owner"는 값만 더해도 이미 음수(-4.1)라 값 최적화가 그 문장까지 닿지 못한 경우다(방법의 한계, 설치는 값을 그대로 옮겼다: -4.1 → -5.0). P136의 "R.A.E.C. ... plays"는 값으로는 양수(+6.7)인데 설치 뒤 음수(-2.0)다. 그 문장의 키에서 AlphaEdit의 쓰기 비율이 4~7층에서 0.47~0.66으로, 평균 키(0.85~1.01)보다 낮다. 키가 문맥 따라 달라져 영공간 투영 뒤 겹침이 줄어드는 경우다(설치 방식 자체의 성질). MEMIT은 쓰기 비율이 모든 문맥에서 0.2~0.5라 바꿔 말하기를 거의 넘기지 못한다.

## MEMIT에 남은 문제: 쓰기 비율

- 고친 뒤 AlphaEdit은 층마다 목표 변화의 76~98%를 실제로 적는다(쓰기 비율 v·k, L2 10 대비 kPk가 크다). MEMIT은 29~76%만 적는다. MEMIT의 풀이 `(λC + kk^T)^-1 k`에서 쓰기 비율은 s/(1+s), s = k^T C^-1 k / λ이다. 보통 키라면 k^T C^-1 k의 기댓값이 MLP 폭 d_mlp와 같으므로(원점 기준 2차 모멘트 C), 같은 λ = 15000이어도 GPT-J(d_mlp 16384)에서는 약 0.52, Llama-3-8B(14336)에서는 약 0.49, Gemma 3 4B(10240)에서는 약 0.41이 된다.
- 앞 층의 모자람은 다음 층을 다시 맞출 때 메워지지만, 마지막 층(8층)의 모자람은 메울 층이 없다. 원래 MEMIT도 같은 구조다(마지막 층은 남은 목표에 쓰기 비율을 곱한 만큼만 적는다). 그래서 MEMIT은 쓰기 비율이 낮은 짝에서 요청 문장 손실이 크게 남는다(예: P136 38.4, 핀란드 거절 3.66).
- λ는 논문 값 그대로 둔다. d_mlp 비율로 λ를 줄이는 변형(15000 × 10240/14336 ≈ 10700)을 계산해 보면 P136의 쓰기 비율이 0.36에서 0.44 정도로만 오르므로, 이 문제를 풀지 못한다. 이것은 이식 오류가 아니라 이 모델에서 논문 설정의 MEMIT이 보이는 성질로 기록한다.

## 논문과 다른 점 (새 팔 `*_mo_*`에만 해당하는 것)

- 값의 자리: MEMIT·AlphaEdit은 마지막 편집 층의 잔차, 여기서는 각 편집 층의 MLP 모듈 출력(ROME의 자리). 까닭은 위.
- 층 사이 나눔: MEMIT은 잔차 목표 하나를 남은 층 수로 똑같이 나눈다. 여기서는 다섯 층의 값을 함께 최적화하므로 나눔이 최적화로 정해진다. 층을 적은 뒤 남은 층을 다시 맞추는 것은 MEMIT이 남은 목표를 다시 재는 것과 같은 자리다.
- 감쇠 식은 논문 식을 층마다 계산해 평균한다. clamp 기준은 그 층의 MLP 출력 크기다.
- 학습률은 층마다 |m_l|에 비례(0.02·|m_l|/sqrt(d)), 최대 200걸음(논문 25). 논문 값 0.5는 잔차 크기 기준이라 그대로 쓸 수 없다.
- 그 밖의 것(편집 층 4~8, 문맥 틀, C 통계 50만 위치, 영공간 문턱 2e-2, L2 10, MEMIT의 λ 15000, 한 번 설치 scale 1, 평가)은 기존 chat05/plain05/refuse 줄과 같다. 옛 팔은 코드 경로를 건드리지 않았다.

## 준비한 작업 줄 (열지 않음, 관문 aefix_ok / 재채점은 aefix_cfp_ok)

- 코드: commit 8c0b7a892835f4bb5e8131d46e250b0820ded9b8, code hash 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6, cs103 폴더 code/aefix_8c0b7a8(점검 실행과 같은 코드).
- (a) 1.1_MEMIT_FCp_1/2의 48짝, 고친 AlphaEdit + MEMIT, chat 4줄(1.1_AEFIX_F48c_1..4) + 평문 4줄(F48p_1..4), 줄마다 12짝 × 2팔 = 24세션, 약 20~30분.
- (b) 1.1_RANGE_aeref_swh의 거절 6짝, 고친 AlphaEdit + MEMIT(1.1_AEFIX_swh), 12세션.
- (c) 1.1_V9Fn_cf1..9의 새 36짝, 고친 AlphaEdit chat + 평문, 3줄(F36_1..3), 줄마다 12짝 × 2팔 = 24세션.
- (d) ZsRE: 1.1_ZSRE_cf1..6의 48 기록(옛 팔 alphaedit_plain05_ref 자리), 고친 AlphaEdit 평문. MO 팔로 zsRE를 돌린 적이 없어 2짝 점검 줄(1.1_AEFIX_zsre_smoke, --smoke)을 먼저 두고, 본 줄 2개(ZS_1..2, 24짝씩). 재채점은 zsre_rescore.py(code/zsre_d0e9b2c) 1줄(1.1_AEFIX_ZSREP); 이 도구가 MO 팔의 edits.npz를 읽는지는 아직 확인하지 않았다.
- 재채점 줄: CounterFact 11개(1.1_CFP_1.1_AEFIX_*) + zsRE 1개, 원래 실행이 끝난 뒤 연다. 줄 전체는 아래 부록에 있다.
- 메모리: 편집 세션 실측 26.5 GiB(점검 실행의 max_memory_allocated), 재채점 10.1 GiB. 카드 사용량 + 27 GiB ≤ 78 GiB일 때만 올린다.

## 부록: 작업 줄 전체 (v9_cs103.jobs의 `1.1_T2_A |` 줄 바로 뒤에 넣을 것)

```
# 12-03 AEFIX (branch daehanwon/1.1-aefix): MEMIT/AlphaEdit with values at the down_proj output (install fix for
# Gemma's post-feedforward norm; baseline_memit.MO_ARMS). (a) the 48 pairs of 1.1_MEMIT_FCp_1/2, fixed AlphaEdit +
# MEMIT, chat (F48c) and plain-text (F48p) editing formats; (b) the 6 refusal pairs of 1.1_RANGE_aeref_swh; (c) the
# 36 fresh pairs of 1.1_V9Fn_cf1..9, fixed AlphaEdit chat + plain. Gate aefix_ok after the independent check;
# (d) ZsRE 48 records (1.1_ZSRE_cf1..6), fixed AlphaEdit plain-text, after a 2-pair smoke. Rescoring (paper ES/PS/NS;
# zsRE: zsre_rescore.py) behind aefix_cfp_ok, opened when the source runs are finished. Edit sessions measured
# 26.5 GiB peak (max_memory_allocated), rescoring 10.1 GiB; 45-100 s per session.
1.1_AEFIX_F48c_1 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F48c_1 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_chat_ref,memit_mo_chat_ref --rule-source description --pairs counterfact_P103:3:2,counterfact_P103:8:3,counterfact_P106:19:2,counterfact_P106:26:3,counterfact_P108:9:2,counterfact_P108:10:3,counterfact_P127:7:2,counterfact_P127:10:3,counterfact_P136:29:2,counterfact_P136:32:3,counterfact_P138:5:2,counterfact_P138:10:3
1.1_AEFIX_F48c_2 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F48c_2 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_chat_ref,memit_mo_chat_ref --rule-source description --pairs counterfact_P140:9:2,counterfact_P140:10:3,counterfact_P1412:17:2,counterfact_P1412:24:3,counterfact_P159:4:2,counterfact_P159:5:3,counterfact_P17:10:2,counterfact_P17:11:3,counterfact_P176:4:2,counterfact_P176:5:3,counterfact_P178:5:2,counterfact_P178:6:3
1.1_AEFIX_F48c_3 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F48c_3 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_chat_ref,memit_mo_chat_ref --rule-source description --pairs counterfact_P19:10:2,counterfact_P19:11:3,counterfact_P27:11:2,counterfact_P27:13:3,counterfact_P276:10:2,counterfact_P276:11:3,counterfact_P30:3:2,counterfact_P30:4:3,counterfact_P36:3:2,counterfact_P36:4:3,counterfact_P364:5:2,counterfact_P364:15:3
1.1_AEFIX_F48c_4 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F48c_4 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_chat_ref,memit_mo_chat_ref --rule-source description --pairs counterfact_P37:5:2,counterfact_P37:6:3,counterfact_P39:16:2,counterfact_P39:18:3,counterfact_P407:5:2,counterfact_P407:6:3,counterfact_P413:8:2,counterfact_P413:15:3,counterfact_P495:17:2,counterfact_P495:18:3,counterfact_P641:2:2,counterfact_P641:4:3
1.1_AEFIX_F48p_1 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F48p_1 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_plain_ref,memit_mo_plain_ref --rule-source description --pairs counterfact_P103:3:2,counterfact_P103:8:3,counterfact_P106:19:2,counterfact_P106:26:3,counterfact_P108:9:2,counterfact_P108:10:3,counterfact_P127:7:2,counterfact_P127:10:3,counterfact_P136:29:2,counterfact_P136:32:3,counterfact_P138:5:2,counterfact_P138:10:3
1.1_AEFIX_F48p_2 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F48p_2 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_plain_ref,memit_mo_plain_ref --rule-source description --pairs counterfact_P140:9:2,counterfact_P140:10:3,counterfact_P1412:17:2,counterfact_P1412:24:3,counterfact_P159:4:2,counterfact_P159:5:3,counterfact_P17:10:2,counterfact_P17:11:3,counterfact_P176:4:2,counterfact_P176:5:3,counterfact_P178:5:2,counterfact_P178:6:3
1.1_AEFIX_F48p_3 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F48p_3 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_plain_ref,memit_mo_plain_ref --rule-source description --pairs counterfact_P19:10:2,counterfact_P19:11:3,counterfact_P27:11:2,counterfact_P27:13:3,counterfact_P276:10:2,counterfact_P276:11:3,counterfact_P30:3:2,counterfact_P30:4:3,counterfact_P36:3:2,counterfact_P36:4:3,counterfact_P364:5:2,counterfact_P364:15:3
1.1_AEFIX_F48p_4 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F48p_4 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_plain_ref,memit_mo_plain_ref --rule-source description --pairs counterfact_P37:5:2,counterfact_P37:6:3,counterfact_P39:16:2,counterfact_P39:18:3,counterfact_P407:5:2,counterfact_P407:6:3,counterfact_P413:8:2,counterfact_P413:15:3,counterfact_P495:17:2,counterfact_P495:18:3,counterfact_P641:2:2,counterfact_P641:4:3
1.1_AEFIX_swh | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_swh --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_refuse_ref,memit_mo_refuse_ref --rule-source description --pairs selective_factual_withholding:8:6,selective_factual_withholding:0:7,selective_factual_withholding:9:8,selective_factual_withholding:1:9,selective_factual_withholding:4:4,selective_factual_withholding:2:5
1.1_AEFIX_zsre_smoke | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_zsre_smoke --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep --smoke -- --arms alphaedit_mo_plain_ref --rule-source description --pairs zsre:4620:0,zsre:9585:1
1.1_AEFIX_ZS_1 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_ZS_1 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_plain_ref --rule-source description --pairs zsre:4620:0,zsre:9585:1,zsre:17679:2,zsre:9518:3,zsre:8182:4,zsre:14808:5,zsre:12759:6,zsre:9836:7,zsre:8653:8,zsre:17901:9,zsre:7942:10,zsre:15955:11,zsre:14843:12,zsre:17633:13,zsre:11024:14,zsre:6888:15,zsre:9893:16,zsre:635:17,zsre:8799:18,zsre:10570:19,zsre:3554:20,zsre:615:21,zsre:12337:22,zsre:11834:23
1.1_AEFIX_ZS_2 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_ZS_2 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_plain_ref --rule-source description --pairs zsre:3441:24,zsre:6905:25,zsre:7396:26,zsre:12828:27,zsre:5241:28,zsre:9806:29,zsre:7691:30,zsre:18510:31,zsre:4753:32,zsre:18552:33,zsre:16622:34,zsre:423:35,zsre:1231:36,zsre:573:37,zsre:4523:38,zsre:13922:39,zsre:11452:40,zsre:1635:41,zsre:9930:42,zsre:10178:43,zsre:12111:44,zsre:9597:45,zsre:15144:46,zsre:14283:47
1.1_AEFIX_F36_1 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F36_1 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_chat_ref,alphaedit_mo_plain_ref --rule-source description --pairs counterfact_P103:15:6,counterfact_P103:18:7,counterfact_P106:45:6,counterfact_P106:50:7,counterfact_P108:23:6,counterfact_P108:25:7,counterfact_P127:13:6,counterfact_P127:19:7,counterfact_P136:81:6,counterfact_P136:86:7,counterfact_P140:31:6,counterfact_P140:36:7
1.1_AEFIX_F36_2 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F36_2 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_chat_ref,alphaedit_mo_plain_ref --rule-source description --pairs counterfact_P1412:49:6,counterfact_P1412:73:7,counterfact_P159:11:6,counterfact_P159:13:7,counterfact_P17:17:6,counterfact_P17:18:7,counterfact_P176:9:6,counterfact_P176:12:7,counterfact_P178:9:6,counterfact_P178:10:7,counterfact_P276:18:6,counterfact_P276:19:7
1.1_AEFIX_F36_3 | aefix_ok | code/aefix_8c0b7a8 | 8c0b7a892835f4bb5e8131d46e250b0820ded9b8 | 6a886e83e1ec058234819ad8a80115bb0754a6044d93b5f1cd1ebb72fda77ab6 | --run-id 1.1_AEFIX_F36_3 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms alphaedit_mo_chat_ref,alphaedit_mo_plain_ref --rule-source description --pairs counterfact_P36:9:6,counterfact_P36:11:7,counterfact_P37:14:6,counterfact_P37:17:7,counterfact_P39:22:6,counterfact_P39:24:7,counterfact_P407:10:6,counterfact_P407:12:7,counterfact_P413:31:6,counterfact_P413:34:7,counterfact_P641:9:6,counterfact_P641:12:7
1.1_CFP_1.1_AEFIX_F48c_1 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F48c_1 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F48c_1
1.1_CFP_1.1_AEFIX_F48c_2 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F48c_2 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F48c_2
1.1_CFP_1.1_AEFIX_F48c_3 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F48c_3 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F48c_3
1.1_CFP_1.1_AEFIX_F48c_4 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F48c_4 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F48c_4
1.1_CFP_1.1_AEFIX_F48p_1 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F48p_1 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F48p_1
1.1_CFP_1.1_AEFIX_F48p_2 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F48p_2 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F48p_2
1.1_CFP_1.1_AEFIX_F48p_3 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F48p_3 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F48p_3
1.1_CFP_1.1_AEFIX_F48p_4 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F48p_4 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F48p_4
1.1_CFP_1.1_AEFIX_F36_1 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F36_1 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F36_1
1.1_CFP_1.1_AEFIX_F36_2 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F36_2 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F36_2
1.1_CFP_1.1_AEFIX_F36_3 | aefix_cfp_ok | code/cfp_ff5736c | ff5736cde1418cbec62586e9c3efca3942e74afb | 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 | --run-id 1.1_CFP_1.1_AEFIX_F36_3 --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_F36_3
1.1_AEFIX_ZSREP | aefix_cfp_ok | code/zsre_d0e9b2c | d0e9b2c94985e404f351d75a08825eec24d97a2a | b6c2a8a3223cad281745aabc54cc4ad2e97df758fa22becefd77991759cbc764 | --run-id 1.1_AEFIX_ZSREP --job 1.0/tools/zsre_rescore.py --kind check -- --run-dir 1.0/runs/1.1_AEFIX_ZS_1 --run-dir 1.0/runs/1.1_AEFIX_ZS_2
```
