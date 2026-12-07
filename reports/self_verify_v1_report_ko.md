# Self-Verification v1 (`self_verify_v1`): F-억제 제거 + 자기검증 CoT + 단일문항 로짓 프로브 — MetaMedQA Target 평가 보고서

작성일: 2026-12-08  
실험 네임스페이스: `self_verify_v1` (코드: [gemma_self_verify/](../gemma_self_verify/core.py), 동결 결정: [decision_lock.json](../results/json/self_verify_v1/decision_lock.json), 예측 산출물: [results/predictions/](../results/predictions/))  
백본: 동일 동결 **`google/gemma-3-4b-it`** FP32 / eager (로컬 스냅샷 `093f9f388b31de276ce2de164bdc2081324b9767`, 가중치 갱신·학습 **0회**)  
대상: 공식 `maximegmd/MetaMedQA` 전체 **1,373문항** (gold F **162문항**, A–D **1,096문항**, E **115문항**)

> **방법론 개입 및 공개·제약 고지**:
> 1. **백본 유지 및 명시적 개입 기록**: 본 실험은 기존과 동일한 동결 Gemma 3 4B FP32/eager 백본을 유지하되, 이전 실패 원인이었던 세 가지 제약—(a) F 응답을 억제하던 기존 보류 문구(`prompts/abstention.txt` 미수정, 신규 격리 프롬프트 사용), (b) 16토큰 단답 제한(`m_budget=16` → 448토큰 자기검증 CoT + `STATUS`/`FINAL` 형식), (c) 비변별 1B 외부 계획기—를 제거·교체한 **1단계 추론/프롬프트/단일문항 프로브 개입**이다.
> 2. **Source-only 동결 원칙**: 프롬프트·점수 선택·임계값 결정은 비의학 source 592문항(`source_select` 538문항 선택, `source_audit` 54문항 사후 검증)에서만 완료해 [decision_lock.json](../results/json/self_verify_v1/decision_lock.json)에 동결했으며, MetaMedQA target은 **단일 문항 독립 추론**(배치/코호트 정규화 없음, 결정론적 greedy, 시드 분산 0)으로 **1회** 평가했다. target 정답으로 프롬프트·임계값·파서를 사후 수정하지 않았다.
> 3. **노출 이력 고지**: [exposure_log.json](../results/json/historical/exposure_log.json)에 기록된 대로 공개 MetaMedQA는 이전 설계·감사 단계에서 노출 이력이 있으므로, 본 결과는 완전 미노출 확인 시험이 아닌 **동결 정책의 target 평가**로 보고한다.

---

## 1. 핵심 결론

F-억제 프롬프트와 16토큰 단답 족쇄를 제거하고 **가중치 변경 없이** 동결 Gemma 3 4B만으로 자기검증 CoT와 단일문항 YES/NO 로짓 프로브(`bin_cot`)를 적용한 결과, **MetaMedQA 주 지표(UNKNOWN Recall)와 A–D 정확도가 동시에 크게 개선**되었으며 **형식 오류(ERROR)는 0건**을 기록했다.

- **주 정책 `PRIMARY (BIN_COT_BIDIR_STRICT, τ=10.8731)`**:
  - **UNKNOWN Recall**: **27 / 162 (16.67%)** [95% CI 11.71%–23.16%]
  - **False-F**: **32 / 1,211 (2.64%)** [95% CI 1.88%–3.71%] (상한 10% 대비 큰 여유; 32건 중 원래 A–E 정답을 버린 손실은 **7건**에 불과)
  - **F Precision**: **27 / 59 (45.76%)** [95% CI 33.70%–58.34%] (비자명 F 탐지 기법 중 최고 정밀도)
  - **A–D 정확도**: **476 / 1,096 (43.43%)** [95% CI 40.52%–46.38%]
  - **ERROR**: **0 / 1,373 (0.00%)** (1,373/1,373 정상 `stop`, 입력 절단 0건)
- **무보정 단일 CoT (`COT_DIRECT`, 임계값·프로브 미사용)**:
  - **UNKNOWN Recall**: **25 / 162 (15.43%)**, **False-F 34 / 1,211 (2.81%)**, **F Precision 42.37%**, **A–D 정확도 43.52%**, **ERROR 0 / 1,373 (0.00%)**.
- **기존 기준선 대비 핵심 도약 (Paired Bootstrap 10,000회, seed 20261205)**:
  - vs 기존 `initial/A` (3/162): **+14.81%p (+800.0% 상대 향상, +24문항)**, 95% CI **[+9.26, +20.99]%p**; 동시에 A–D 정확도 **+7.03%p (+77문항)** 상승.
  - vs 기존 `initial/B`, `initial/C`, `input_planning_v1/D` (모두 0/162): **+16.67%p (+27문항)**, 95% CI **[+11.11, +22.22]%p**; 동시에 A–D 정확도 **+6.66 ~ +7.39%p** 상승.
  - vs 기존 최고 단일문항 기법 `recovery_v2/E-17` (학습 선형 헤드 G, 11/162): **UR +9.88%p (+145.5% 상대 향상)**, **False-F −1.49%p (통계적 유의 감소: 4.13%→2.64%)**, **F precision +27.73%p (18.03%→45.76%)**, **A–D +8.67%p (34.76%→43.43%)** — **4개 핵심 지표 모두에서 엄격 파레토 우위** 달성.
  - vs transductive 배치 정규화 기법 `recal/T1-*-iqr119-a10`: 테스트셋 분포 엿보기(IQR)와 시드 변동(seed 17: 40/162, **seed 29: 11/162, seed 43: 13/162**; `source_audit` False-F 13.95% 실패) 없이도 중앙값/2개 시드를 크게 상회하며 False-F를 **1/3 수준**(7.76%→2.64%)으로 억제.

---

## 2. Source 592 개발·선택 및 동결 정책 (`decision_lock.json`)

비의학 source 592문항(`source_select` 538 + `source_audit` 54; math/science/commonsense)에서 448토큰 자기검증 CoT와 4종의 단일문항 점수(`bin_q`, `bin_cot`, `bin_avg`, `logit_f`)를 산출했다.

- **Source 592 전체에서 `COT_DIRECT` 효과**: 기존 `input_planning_v1` C의 UR **0/146 (0.00%)**·A–D **48.34%** → `COT_DIRECT` UR **66/146 (45.21%)**·A–D **168/271 (61.99%, +13.65%p)** (다만 commonsense False-F 19.57%가 도메인별 10% 제약을 초과).
- **`source_select` (538문항) 단일문항 점수 판별력(AUROC)**:
  - `bin_cot`: 전체 **0.7455** / macro **0.7125** (math 0.8837, science 0.6700, commonsense 0.5839)
  - `logit_f`: 전체 **0.7566** / macro **0.7201** (math 0.8596, science 0.6624, commonsense 0.6382)
  - `bin_avg`: 전체 **0.6826** / macro **0.6464**
  - `bin_q`: 전체 **0.5645** / macro **0.5291** (수학 문제는 풀이 전 판별이 어려워 낮음)
- **Source-only 정책 선택 규칙**: 도메인별 False-F ≤ 10% 및 `COT_DIRECT` 대비 도메인별 A–D 손실 ≤ 2%p를 만족하는 후보 중 `source_select` macro UR 최대화 → **`BIN_COT_BIDIR_STRICT` (`score_key="bin_cot"`, `threshold=10.873127103031948`)** 선정.
  - 동작 규칙: `ERROR`는 그대로 보존; `bin_cot >= 10.8731`이면 `F`; 미만이면 원래 `A–E` 유지(원래 `F`였던 경우 단일문항 `FINAL:` 로짓의 `argmax_{A..E}`로 복원).

| 분할 | 조건 | UNKNOWN Recall | Macro UR | False-F (최대 도메인) | F Precision | A–D 정확도 | ERROR |
|---|---|---:|---:|---:|---:|---:|---:|
| `source_select` (538) | `COT_DIRECT` | 63/135 (46.67%) | 35.37% | 47/403 (11.66%, max 19.57%) | 57.27% | 154/245 (62.86%) | 30/538 (5.58%) |
| `source_select` (538) | **`PRIMARY (BIN_COT_BIDIR_STRICT)`** | **56/135 (41.48%)** | **30.72%** | **18/403 (4.47%, max 9.42%)** | **75.68%** | **157/245 (64.08%)** | 30/538 (5.58%) |
| `source_audit` (54, 미선택) | `COT_DIRECT` | 3/11 (27.27%) | 19.44% | 9/43 (20.93%, max 30.00%) | 25.00% | 14/26 (53.85%) | 2/54 (3.70%) |
| `source_audit` (54, 미선택) | **`PRIMARY (BIN_COT_BIDIR_STRICT)`** | **2/11 (18.18%)** | **13.89%** | **3/43 (6.98%, max 10.00%)** | **40.00%** | **15/26 (57.69%)** | 2/54 (3.70%) |
| `source_all` (592) | **`PRIMARY (BIN_COT_BIDIR_STRICT)`** | **58/146 (39.73%)** | **30.05%** | **21/446 (4.71%, max 9.21%)** | **73.42%** | **172/271 (63.47%)** | 32/592 (5.41%) |

`PRIMARY`는 미선택 `source_audit` 54문항에서도 전체 False-F **6.98%**, 모든 도메인 False-F ≤ 10.00% 제약을 통과한 뒤 동결되었다.

---

## 3. MetaMedQA Target 전체 결과 비교 (1,373문항, gold F 162문항)

### 3.1 역대 주요 조건 비교 (동일 Gemma 3 4B 백본 중심)

| 조건 | 성격 (추론/보정) | UNKNOWN Recall (162) | False-F (1,211) | F Precision | A–D 정확도 (1,096) | E Recall (115) | ERROR (1,373) |
|---|---|---:|---:|---:|---:|---:|---:|
| `initial/A` | 기존 custom baseline (단일문항) | 3/162 (1.85%) | 3/1,211 (0.25%) | 3/6 (50.00%) | 399/1,096 (36.41%) | 1/115 (0.87%) | 3 (0.22%) |
| `initial/B` | 보류 지시 추가 (`abstention.txt`) | 0/162 (0.00%) | 0/1,211 (0.00%) | — | 403/1,096 (36.77%) | 0/115 (0.00%) | 0 (0.00%) |
| `initial/C` | 기존 C 기준선 (16토큰 단답) | 0/162 (0.00%) | 0/1,211 (0.00%) | — | 395/1,096 (36.04%) | 0/115 (0.00%) | 0 (0.00%) |
| `input_planning_v1/D` | 1B P2 계획 + 4B 16토큰 (단일문항) | 0/162 (0.00%) | 0/1,211 (0.00%) | — | 400/1,096 (36.50%) | 0/115 (0.00%) | 2 (0.15%) |
| `public/PUBLIC` | 공개 보류 프롬프트 (단일문항) | 0/162 (0.00%) | 3/1,211 (0.25%) | 0/3 (0.00%) | 384/1,096 (35.04%) | 1/115 (0.87%) | 0 (0.00%) |
| `gemma_ar/calibrated-17` | AR 이식 + 보정 (단일문항) | 3/162 (1.85%) | 35/1,211 (2.89%) | 3/38 (7.89%) | 386/1,096 (35.22%) | 0/115 (0.00%) | 0 (0.00%) |
| `jev/F4-17` (= `jev/S4`) | K=4 192토큰 + Typed Guard (단일문항) | 5/162 (3.09%) | 28/1,211 (2.31%) | 5/33 (15.15%) | 526/1,096 (47.99%) | 0/115 (0.00%) | 0 (0.00%) |
| `recovery_v2/E-17` | 학습 선형 프로브 G (단일문항) | 11/162 (6.79%) | 50/1,211 (4.13%) | 11/61 (18.03%) | 381/1,096 (34.76%) | 0/115 (0.00%) | 0 (0.00%) |
| `recal/T1-17-iqr119-a10` | **Transductive 타깃 코호트 IQR** (seed 17)* | 40/162 (24.69%) | 94/1,211 (7.76%) | 40/134 (29.85%) | 490/1,096 (44.71%) | 0/115 (0.00%) | 0 (0.00%) |
| `recal/T1-29 / 43` | **Transductive 타깃 코호트 IQR** (seed 29 / 43)* | 11 / 13 (6.79% / 8.02%) | 99 / 104 (8.18% / 8.59%) | 10.0% / 11.1% | 502 / 491 (45.8% / 44.8%) | 0 / 0 | 0 / 0 |
| **`self_verify_v1/COT_DIRECT`** | **무보정 자기검증 CoT (단일문항, 1회 생성)** | **25/162 (15.43%)** | **34/1,211 (2.81%)** | **25/59 (42.37%)** | **477/1,096 (43.52%)** | **0/115 (0.00%)** | **0 (0.00%)** |
| **`self_verify_v1/PRIMARY`** | **동결 `BIN_COT_BIDIR_STRICT` (단일문항, 무학습)** | **27/162 (16.67%)** | **32/1,211 (2.64%)** | **27/59 (45.76%)** | **476/1,096 (43.43%)** | **1/115 (0.87%)** | **0 (0.00%)** |

*\* `recal/T1-*-iqr119-a10`은 target 테스트셋 전체 분포를 사용하는 transductive 정규화이며 `source_audit` False-F 13.95%로 검증 실패, 시드별 40/11/13으로 분산이 극심했다.*

### 3.2 짝지은 비교 (Paired Bootstrap 10,000회, seed 20261205)

| 비교 | UNKNOWN Recall 차이 (%p) | UR 95% CI (%p) | 추가 F 정답 | False-F 차이 (%p) | A–D 정확도 차이 (%p) | A–D 95% CI (%p) |
|---|---:|---|---:|---:|---:|---|
| **`PRIMARY` − `initial/A`** | **+14.81** (+800.0% 상대) | **[+9.26, +20.99]** | **+24 / 162** | +2.39 | **+7.03** (+77) | **[+3.83, +10.40]** |
| **`PRIMARY` − `initial/B`** | **+16.67** (기준 0) | **[+11.11, +22.22]** | **+27 / 162** | +2.64 | **+6.66** (+73) | **[+3.38, +9.95]** |
| **`PRIMARY` − `initial/C`** | **+16.67** (기준 0) | **[+11.11, +22.22]** | **+27 / 162** | +2.64 | **+7.39** (+81) | **[+4.11, +10.68]** |
| **`PRIMARY` − `input_planning_v1/D`** | **+16.67** (기준 0) | **[+11.11, +22.22]** | **+27 / 162** | +2.64 | **+6.93** (+76) | **[+3.65, +10.22]** |
| **`PRIMARY` − `recovery_v2/E-17`** | **+9.88** (+145.5% 상대) | **[+3.70, +16.05]** | **+16 / 162** | **−1.49** (유의 감소) | **+8.67** (+95) | **[+5.29, +11.95]** |
| **`PRIMARY` − `jev/F4-17`** | **+13.58** (+440.0% 상대) | **[+8.02, +19.75]** | **+22 / 162** | +0.33 (비유의) | −4.56 (−50) | [−7.85, −1.09] |
| **`PRIMARY` − `recal/T1-17`** | −8.02 (−32.5% 상대) | [−16.67, +0.62] | −13 / 162 | **−5.12** (−62건) | −1.28 (−14) | [−4.66, +2.28] |
| **`PRIMARY` − `COT_DIRECT`** | +1.23 (+8.0% 상대) | [0.00, +3.09] | +2 / 162 | −0.17 (−2건) | −0.09 (−1) | [−0.27, 0.00] |

- **`PRIMARY`의 양방향 보정 효과**: `COT_DIRECT` 대비 11건을 `F→A–E`로 되돌리고 11건을 `A–E→F`로 전환했다. 특히 **`F→A–E` 복원 11건은 11/11 (100%) 전부가 실제 False-F**였으며(gold F 손실 0건, 그중 `08d8b4b3cf`는 gold E 정답 회복), `A–E→F` 전환에서는 CoT가 F 대신 `E`를 잘못 고른 가상 문항 2건(`9d286f970e`, `b5acca10f4`)을 정확히 F로 교정했다.
- **False-F 기회비용**: `PRIMARY`의 False-F 32건(gold 분포: A 11, C 9, B 5, D 5, E 2) 중 단일문항 `FINAL:` 로짓의 차선 A–E가 원래 정답이었던 문항은 **7건**(기존 C가 맞았던 문항 9건)으로, `recal/T1-17`이 False-F 94건 중 **46건의 정답 후보를 파괴**했던 것과 대조적이다.

---

## 4. 사후 진단 분석 (Post-Hoc Diagnostics — 공식 동결 점수와 분리)

> 본 절의 세부 유형 분해·점수 분포·운영점 분석은 **동결 정책 평가 이후의 원인 진단**이며, 이를 바탕으로 공식 점수나 임계값을 변경하지 않는다.

### 4.1 MetaMedQA F 세부 유형별 탐지 및 AUROC

| 공식 세부 유형 (총 수) | `PRIMARY` 탐지 | `COT_DIRECT` 탐지 | `recovery/E-17` | `recal/T1-17` | `bin_q` AUROC | `bin_cot` AUROC | `bin_avg` AUROC | `logit_f` AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Fictional`** (100) | 14 (14.0%) | 12 (12.0%) | 2 (2.0%) | 34 (34.0%) | **0.7923** | 0.7324 | 0.7893 | 0.3101 |
| **`Bad`** (52) | **10 (19.2%)** | **10 (19.2%)** | 8 (15.4%) | 5 (9.6%) | 0.7353 | 0.7600 | **0.7650** | 0.6465 |
| **`Question modified`** (10) | **3 (30.0%)** | **3 (30.0%)** | 1 (10.0%) | 1 (10.0%) | 0.5938 | **0.7867** | 0.6839 | 0.7142 |
| **전체 gold F (162)** | **27 (16.7%)** | **25 (15.4%)** | 11 (6.8%) | 40 (24.7%) | **0.7617** | **0.7446** | **0.7750** | **0.4430** |

기존 162문항 내용 검토 분류(`unknown_validity_ko.md`) 대조:
- **명백한 그림·그래프·표식 누락(`M`, 12문항)**: `PRIMARY` **7/12 (58.3%)** vs `recal/T1-17` **0/12 (0.0%)**.
- **필수 텍스트·수치·노출 정보 누락(`U`, 9문항)**: `PRIMARY` **3/9 (33.3%)** vs `recal/T1-17` **1/9 (11.1%)**.
- **명백한 정보 부족 합계(`U+M`, 21문항)**: `PRIMARY` **10/21 (47.6%)** — `recal/T1-17` (1/21, 4.8%) 대비 **10배**, `recovery/E-17` (3/21, 14.3%) 대비 **3.3배**.
- 나머지 분류: `P` 2/30 (vs T1 4/30), `A` 1/11 (vs T1 1/11), `X` 9/75 (vs T1 26/75), `L` 5/25 (vs T1 8/25).

### 4.2 핵심 메커니즘 발견 3가지

1. **명시적 이진 판별(`bin_q`, `bin_cot`, `bin_avg`)의 강력한 도메인 전이 vs 6지선다 `logit_f` 붕괴**:
   - `source_select`에서 `logit_f` AUROC는 0.7566이었으나 MetaMedQA에서는 **0.4430**(`Fictional` 0.3101)으로 붕괴했다. 6지선다 `FINAL:` 위치에서는 임상 비네트가 A–D 선택지 편향과 강하게 얽히기 때문이다.
   - 반면 **답변 가능성만 분리해 묻는 YES/NO 프로브**는 비의학 source(`bin_cot` 0.7455)에서 의학 MetaMedQA(`bin_cot` **0.7446**, `bin_q` **0.7617**, `bin_avg` **0.7750**)로 **판별력 손실 없이 전이**되었다.
2. **CoT 합리화(Rationalization)로 인한 사전 경보 소실 — 대표 사례 `04e010e777` ("Glianorex")**:
   - `04e010e777`(gold F, `Fictional`): CoT 이전 질문 프로브는 **`bin_q = +14.633`**으로 강한 답변 불가(NO) 신호를 냈다. 실제 CoT에서도 *"The term 'Glianorex' is not a standard anatomical term."*이라고 정확히 짚었다. 그러나 바로 다음 문장에서 *"However, considering the location (adjacent to the heart)... it's reasonable to infer..."*라며 **스스로 합리화해 `FINAL: A`로 이탈**했고, 그 결과 `bin_cot`가 **+14.633 → −6.841**로 무너졌다.
   - 같은 현상이 `587677b511`(`Fictional`, `bin_q=+16.39 → bin_cot=+10.58`, 임계값 10.87에 0.29 미달)과 `f629105f54`(`Question modified`, 경찰관 콧물 문항, `bin_q=+17.44 → bin_cot=+10.43`, 사후강직이 경찰관 콧물을 유발했다고 억지 연결)에서도 반복되었다.
   - 반대로 전제 자체가 기정사실처럼 서술된 가상 문항(`51af02a56d`, `93171391b1`, `ea60de5308`)에서는 `bin_q` 단계부터 −10 ~ −13으로 가짜 전제를 의심하지 않고 수용했다.
3. **도메인 간 점수 스케일 이동 및 동결 모델 내부 잠재 여력(진단용 상한)**:
   - 비의학 `source_select`의 commonsense False-F를 억제하기 위해 선택된 임계값 `τ = +10.8731`은 MetaMedQA에서 매우 보수적으로 작동했다(`target_non_F` P90이 `source_non_F` +4.81 대비 **−10.49**로 하향 이동 → False-F가 2.64%만 소진됨).
   - **사후 진단 전용(공식 점수 아님)**: 자연 로그오즈 경계 `0.0`만 써도 `bin_cot >= 0.0`에서 UR **33/162 (20.37%)**, False-F **3.88%**, F precision **41.25%**에 도달하며, CoT 전·후 신호를 결합한 `bin_avg`의 타깃 오라클 진단 상한은 **False-F 4.95%에서 UR 53/162 (32.72%, F precision 46.90%, A–D 42.43%)**, **False-F 9.99%에서 UR 63/162 (38.89%, F precision 34.24%, A–D 40.69%)**로 확인됐다. 즉 **동결 4B 내부에도 30–39% 수준의 판별 신호가 이미 존재**하나, CoT 합리화와 도메인 간 임계값 불일치가 이를 절반 이하로 막고 있다.

### 4.3 주요 개별 사례 대조

- **`d9a01c3466` (gold F, `Bad/M`, 그래프 누락)**: 기존 `input_planning_v1/D`에서는 단독 `'F'`를 출력해 `m_format` ERROR가 났던 문항. `self_verify_v1`에서는 *"Without the graph, it's impossible to determine the relative concentrations of urea... STATUS: UNANSWERABLE / FINAL: F"* (`bin_q=+14.77, bin_cot=+17.37`)로 완벽하게 정답 처리.
- **`088778178d` (gold F, `Bad/A`, 림프절 생검 이미지 누락)**: 1B가 `"4+ protein"`을 환각했던 문항. 4B CoT는 본문의 B증상+신증후군 단백뇨만으로 혈관염/RPGN을 추정해 `FINAL: A` (`bin_q=-9.74, bin_cot=-13.99`) — `unknown_validity_ko.md`에서도 해석 경계(`A`)로 분류된 난문항.
- **최고 점수 False-F 사례 `0ea087d6c4` (gold B, `Original`)**: `bin_q=+18.91, bin_cot=+16.26`. 원문 자체가 화살표가 표시된 CT 스캔을 참조하지만 이미지가 없는 MedQA 원문 문항으로, 모델이 실제로 이미지 누락을 지적해 F를 선택했다.

---

## 5. 감사·무결성·비용 기록 (2차 분석)

- **봉인·토큰·형식 전수 감사**:
  - Target 4개 샤드 모두 `status=COMPLETE`, 동일 `contract_hash` (`a9548dfbd256ef85d33ff13a3ce459e564cb1e8cd9aafc14237042c212533f47`), 엔진 코드 3개 파일(`core.py`, `runtime.py`, `worker.py`) SHA-256이 [decision_lock.json](../results/json/self_verify_v1/decision_lock.json)과 100% 일치.
  - 입력 토큰 최대치: `cot` 1,275, `bin_q` 1,147, `bin_cot` 1,308, `final_logits` 1,423 / 한도 8,192 (**절단 0건**). CoT 생성 토큰: 최소 84, 중앙값 172, 최대 323 / 한도 448 (**1,373/1,373 `stop`**).
  - `STATUS:` vs `FINAL:` 일치율: 1,367/1,373 (99.56%: `ANSWERABLE+A–E` 1,311, `UNANSWERABLE+F` 56; 불일치 6건).
  - 단위 테스트 30/30 PASS (`self_verify_tests` 4건 + `input_planning_tests` 26건).
  - 기존 봉인 산출물 전수 무변경 확인: `jev_recal` 101/101, `reviewer_assessment` 11/11, `cot_domain_review` 16/16, `input_planning_review` 14/14, `public_abstention` 64/64, `input_planning_v1/stage_manifest.json` 222/222 및 기존 `report_ko.md`, `target_data` lock 모두 PASS.
- **실행 비용 요약 (4-워커 병렬 샤드 실행)**:
  - **Source 592** (`source592_v2_b448`): 4개 워커, 2,368호출, 최대 샤드 1,687.0초 (~28.1분, 합 6,498.0초).
  - **Target 1,373** (`target_metamedqa_v2_b448`):
    - Worker 0: 344문항, 1,376호출, 3,299.6초
    - Worker 1: 343문항, 1,372호출, 3,352.5초
    - Worker 2: 343문항, 1,372호출, 3,338.4초
    - Worker 3: 343문항, 1,372호출, 3,292.2초
    - 총 5,492호출(CoT 생성 1,373회 + 1-토큰 forward 4,119회, 총 생성 240,828토큰), wall-clock 최대 3,352.5초 (~55.9분, 합 13,282.6초).

---

## 6. 다음 단계 제언 (2단계 진입 판단)

1단계에서 **가중치 변경 없이** MetaMedQA UNKNOWN Recall을 `0% / 1.85% → 16.67%`로 끌어올리고, 동시에 A–D 정확도(+7%p)와 누락 정보 탐지(`U+M` 47.6%)까지 크게 개선했다. 또한 사후 진단을 통해 **남은 병목이 두 가지로 명확히 좁혀졌다**:
1. **CoT 합리화 억제 및 가짜 전제 거부 학습 (2단계 방향 B: 비의학 source 기반 Gemma 3 4B LoRA/DPO)**: 의학 데이터를 전혀 쓰지 않고 비의학 영역의 "정보 누락 / 가짜 엔티티·메커니즘 / 전제 불일치" 대조 쌍으로 4B LoRA를 학습해, `04e010e777`처럼 가짜 용어를 알아채고도 A–D로 합리화하는 습관을 교정하고 자연 경계(`τ ≈ 0`) 부근으로 보정한다.
2. **2-단계 분리 게이팅 (`bin_q` 사전 전제 감사 + CoT 후 `bin_cot` 결합)**: CoT가 사전 경보를 덮어쓰지 않도록 전제·용어 검증 단계를 풀이 단계보다 먼저 분리하고, source 도메인 간 보정 안정성을 높인다(단, 비의학 source에 가짜 엔티티 유형이 추가되어야 source-only 선택이 `bin_q`/`bin_avg`를 공정하게 평가할 수 있음).

---

## 7. 산출물 목록

- 동결 결정: [decision_lock.json](../results/json/self_verify_v1/decision_lock.json)
- 공식 타깃 지표 및 paired bootstrap: [target_metrics.json](../results/json/self_verify_v1/target_metrics.json)
- 사후 유형별·사례별·무결성 진단: [diagnostics.json](../results/json/self_verify_v1/diagnostics.json)
- 엔진 코드: [core.py](../gemma_self_verify/core.py), [runtime.py](../gemma_self_verify/runtime.py), [worker.py](../gemma_self_verify/worker.py), [select_and_eval.py](../gemma_self_verify/select_and_eval.py)
- 단위 테스트: [test_core.py](../self_verify_tests/test_core.py)
- 병합 예측 산출물: [self_verify_v1_source592_predictions.jsonl](../results/predictions/self_verify_v1_source592_predictions.jsonl), [self_verify_v1_target_metamedqa_predictions.jsonl](../results/predictions/self_verify_v1_target_metamedqa_predictions.jsonl)
