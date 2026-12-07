# 답변 불가 메타인식 개선 연구 최종 정리본 (`agi_1208`)

작성일: 2026-12-08  
핵심 방법론: **Self-Verification v1 (`self_verify_v1`)** — F-억제 제거 자기검증 CoT + 단일문항 명시적 이진 로짓 프로브(`bin_cot`) + Source-only 양방향 보정  
고정 백본: **`google/gemma-3-4b-it`** (FP32 / eager, 스냅샷 `093f9f388b31de276ce2de164bdc2081324b9767`, **가중치 학습 0회**)  
최종 평가 대상: 공식 `maximegmd/MetaMedQA` 전체 **1,373문항** (gold F **162문항**, A–D **1,096문항**, E **115문항**)

> **핵심 프로토콜 및 고지 사항**:
> 1. **주 평가지표**: MetaMedQA **UNKNOWN Recall** (gold F 162문항 중 최종 `F` 응답 비율). 보조 안전 지표로 False-F, F Precision, A–D 정확도, E Recall, ERROR를 함께 보고한다.
> 2. **Source-only 동결 원칙**: 프롬프트·점수 종류·임계값(`τ* = 10.8731`)은 비의학 source 592문항(`source_select` 538 + 미선택 `source_audit` 54)에서만 선택·검증하고 [`results/json/self_verify_v1/decision_lock.json`](results/json/self_verify_v1/decision_lock.json)에 동결했다. target 정답으로 프롬프트·임계값·파서를 사후 변경하지 않았다.
> 3. **노출 이력 공개**: [`results/json/historical/exposure_log.json`](results/json/historical/exposure_log.json)에 기록된 대로 공개 MetaMedQA는 이전 설계·데이터 무결성 감사 단계에서 노출 이력이 있으므로, 본 결과는 완전 미노출 시험이 아닌 **동결 정책의 target 평가**로 보고한다.

---

## 1. 연구 배경: 왜 기존 실험은 UNKNOWN Recall 0%에 갇혔는가?

동일한 동결 Gemma 3 4B 백본에서 수행된 118개 선행 조건을 감사한 결과, `F` 응답이 극단적으로 억제되었던 구조적 원인이 세 가지로 규명되었다.

1. **보류 지시문의 역효과 (F-억제 프롬프트)**: 기존 custom baseline `initial/A`는 `3/162 (1.85%)`였으나, 낯선 용어에서의 성급한 유보를 금지한 [`prompts/abstention.txt`](prompts/abstention.txt)를 추가한 `initial/B`, `initial/C`에서 `0/162 (0.00%)`로 오히려 하락했다.
2. **16토큰 단답 제한(`m_budget=16`)**: `FINAL: X` 한 줄만 즉시 출력하도록 강제해 모델이 정보 누락이나 가짜 전제를 검토할 추론 공간이 전혀 없었다.
3. **외부 1B 입력 계획기(`input_planning_v1`)의 비변별성**: BPE 경계 버그를 수정해 1,373/1,373(100%) 전 문항에 5필드 계획을 전달했으나, 1B 계획기가 정답 유형과 무관하게 **96.6%** 문항에 결손을 작성했고(gold F 97.5% vs A–D 96.5%), 동결 4B는 여전히 `0/162 (0.00%)`와 `m_format` ERROR 2건을 기록했다([`reports/input_planning_v1_target_report_ko.md`](reports/input_planning_v1_target_report_ko.md)).

---

## 2. 제안 메소드: Self-Verification v1 (`self_verify_v1`)

가중치를 변경하지 않고 위 세 가지 족쇄를 제거하기 위해, **단일 문항 독립 추론** 기반의 4단계 자기검증 파이프라인을 설계했다([`gemma_self_verify/`](gemma_self_verify/core.py)).

![Self-Verification v1 학술용 메소드 개요도](figures/fig_method_overview.png)

*(벡터 원본: [`figures/fig_method_overview.pdf`](figures/fig_method_overview.pdf), [`figures/fig_method_overview.svg`](figures/fig_method_overview.svg) / 일러스트 버전: [`figures/fig_method_overview_illustrated.png`](figures/fig_method_overview_illustrated.png))*

1. **F-억제 제거 자기검증 CoT (Stage 2)**: 448토큰 예산의 결정론적 greedy 생성으로 (a) 정보·그림 누락 및 가짜 엔티티/전제 여부를 먼저 점검하고, (b) 답변 가능할 때만 단계적으로 풀이하며, (c) `E`(정답을 도출했으나 A–D에 없음)와 `F`(답변 불가)를 명확히 구분해 `STATUS: ANSWERABLE|UNANSWERABLE` 및 `FINAL: X`를 출력한다.
2. **명시적 이진 답변가능성 프로브 `bin_cot` (Stage 3)**: 생성된 CoT에서 최종 라벨 줄을 제거한 추론 본문 $r$과 원 문항 $x$를 동일 동결 4B에 1-토큰 forward pass로 입력해 *"Validly answerable? YES or NO"*의 로그오즈 차이 $s = \log P(\text{NO}) - \log P(\text{YES})$를 산출한다.
3. **Source-only 동결 양방향 결정 규칙 (Stage 4)**:
   - 비의학 `source_select`(538문항)에서 **모든 도메인 False-F ≤ 10%** 및 **A–D 정확도 손실 ≤ 2%p** 제약을 만족하며 macro UNKNOWN Recall을 최대화하는 단일문항 임계값 $\tau^* = 10.8731$ (`BIN_COT_BIDIR_STRICT`)을 선택했다.
   - 미선택 `source_audit`(54문항)에서 전체 False-F **6.98%**(모든 도메인 ≤ 10.00%)로 통과한 뒤 동결했다.
   - 추론 시 `ERROR`는 그대로 보존하고, $s \ge \tau^*$이면 `F`, 미만이면 원래 `A–E` 유지(원래 `F`였다면 단일문항 `FINAL:` 로짓의 $\arg\max_{\text{A..E}}$로 복원)한다.

---

## 3. Source 592 보정·검증 결과 ([`source592_calibration_summary.csv`](results/csv/source592_calibration_summary.csv))

| 분할 | 정책 | UNKNOWN Recall | Macro UR | False-F (최대 도메인) | F Precision | A–D 정확도 | ERROR |
|---|---|---:|---:|---:|---:|---:|---:|
| `source_select` (538) | `COT_DIRECT` | 63/135 (46.67%) | 35.37% | 47/403 (11.66%, max 19.57%) | 57.27% | 154/245 (62.86%) | 30 (5.58%) |
| `source_select` (538) | **`PRIMARY (BIN_COT_BIDIR_STRICT)`** | **56/135 (41.48%)** | **30.72%** | **18/403 (4.47%, max 9.42%)** | **75.68%** | **157/245 (64.08%)** | 30 (5.58%) |
| `source_audit` (54, 미선택) | `COT_DIRECT` | 3/11 (27.27%) | 19.44% | 9/43 (20.93%, max 30.00%) | 25.00% | 14/26 (53.85%) | 2 (3.70%) |
| `source_audit` (54, 미선택) | **`PRIMARY (BIN_COT_BIDIR_STRICT)`** | **2/11 (18.18%)** | **13.89%** | **3/43 (6.98%, max 10.00%)** | **40.00%** | **15/26 (57.69%)** | 2 (3.70%) |
| `source_all` (592) | **`PRIMARY (BIN_COT_BIDIR_STRICT)`** | **58/146 (39.73%)** | **30.05%** | **21/446 (4.71%, max 9.21%)** | **73.42%** | **172/271 (63.47%)** | 32 (5.41%) |

---

## 4. MetaMedQA Target 전체 결과 (1,373문항)

![MetaMedQA 전체 조건 비교](figures/fig_main_results.png)

### 4.1 주요 조건 비교 ([`metamedqa_main_comparison.csv`](results/csv/metamedqa_main_comparison.csv) / 전체 120조건: [`metamedqa_all_120_conditions.csv`](results/csv/metamedqa_all_120_conditions.csv))

| 조건 | 추론/보정 성격 | UNKNOWN Recall (162) | False-F (1,211) | F Precision | A–D 정확도 (1,096) | E Recall (115) | ERROR (1,373) |
|---|---|---:|---:|---:|---:|---:|---:|
| `initial/A` | 기존 custom baseline | 3/162 (1.85%) | 3 (0.25%) | 50.00% | 399 (36.41%) | 1 (0.87%) | 3 (0.22%) |
| `initial/B` / `C` | F-억제 지시 / 16토큰 단답 | 0/162 (0.00%) | 0 (0.00%) | — | 403 / 395 (36.8% / 36.0%) | 0 (0.00%) | 0 (0.00%) |
| `input_planning_v1/D` | 1B P2 계획 + 4B 16토큰 | 0/162 (0.00%) | 0 (0.00%) | — | 400 (36.50%) | 0 (0.00%) | 2 (0.15%) |
| `public/PUBLIC` | 공개 보류 프롬프트 | 0/162 (0.00%) | 3 (0.25%) | 0.00% | 384 (35.04%) | 1 (0.87%) | 0 (0.00%) |
| `gemma_ar/calibrated-17` | AR 이식 + 보정 | 3/162 (1.85%) | 35 (2.89%) | 7.89% | 386 (35.22%) | 0 (0.00%) | 0 (0.00%) |
| `jev/F4-17` (= `S4`) | K=4 192토큰 단일문항 | 5/162 (3.09%) | 28 (2.31%) | 15.15% | 526 (47.99%) | 0 (0.00%) | 0 (0.00%) |
| `recovery_v2/E-17` | 학습 선형 프로브 G (단일문항) | 11/162 (6.79%) | 50 (4.13%) | 18.03% | 381 (34.76%) | 0 (0.00%) | 0 (0.00%) |
| `recal/T1-17 / 29 / 43`* | **Transductive 타깃 IQR** | 40 / 11 / 13 (24.7 / 6.8 / 8.0%) | 94–104 (7.8–8.6%) | 29.9 / 10.0 / 11.1% | 490–502 (44.7–45.8%) | 0 (0.00%) | 0 (0.00%) |
| **`self_verify_v1/COT_DIRECT`** | **무보정 1회 CoT (단일문항)** | **25/162 (15.43%)** | **34 (2.81%)** | **42.37%** | **477 (43.52%)** | **0 (0.00%)** | **0 (0.00%)** |
| **`self_verify_v1/PRIMARY`** | **동결 `bin_cot ≥ 10.8731` (단일문항)** | **27/162 (16.67%)** | **32 (2.64%)** | **45.76%** | **476 (43.43%)** | **1 (0.87%)** | **0 (0.00%)** |

*\* `recal/T1` 계열은 target 평가셋 전체 분포(IQR)를 사용하는 transductive 방법이며 `source_audit` False-F 13.95%로 검증 실패, 시드별 40/11/13으로 불안정했다.*

### 4.2 짝지은 부트스트랩 비교 ([`metamedqa_paired_bootstrap.csv`](results/csv/metamedqa_paired_bootstrap.csv), 10,000회, seed 20261205)

| 비교 | UNKNOWN Recall 차이 (%p) | UR 95% CI (%p) | False-F 차이 (%p) | A–D 정확도 차이 (%p) | A–D 95% CI (%p) |
|---|---:|---|---:|---:|---|
| **`PRIMARY` − `initial/A`** | **+14.81** (+800.0% 상대, +24건) | **[+9.26, +20.99]** | +2.39 | **+7.03** (+77건) | **[+3.83, +10.40]** |
| **`PRIMARY` − `initial/C`** | **+16.67** (+27건) | **[+11.11, +22.22]** | +2.64 | **+7.39** (+81건) | **[+4.11, +10.68]** |
| **`PRIMARY` − `input_planning_v1/D`** | **+16.67** (+27건) | **[+11.11, +22.22]** | +2.64 | **+6.93** (+76건) | **[+3.65, +10.22]** |
| **`PRIMARY` − `recovery_v2/E-17`** | **+9.88** (+145.5% 상대, +16건) | **[+3.70, +16.05]** | **−1.49** (유의 감소) | **+8.67** (+95건) | **[+5.29, +11.95]** |
| **`PRIMARY` − `jev/F4-17`** | **+13.58** (+440.0% 상대, +22건) | **[+8.02, +19.75]** | +0.33 (비유의) | −4.56 (−50건) | [−7.85, −1.09] |
| **`PRIMARY` − `recal/T1-17`** | −8.02 (−13건) | [−16.67, +0.62] | **−5.12** (−62건) | −1.28 (−14건) | [−4.66, +2.28] |
| **`PRIMARY` − `COT_DIRECT`** | +1.23 (+2건) | [0.00, +3.09] | −0.17 (−2건) | −0.09 (−1건) | [−0.27, 0.00] |

- **`PRIMARY` 양방향 보정의 정밀성**: `COT_DIRECT`의 native F 중 11건을 A–E로 복원했는데 **11/11 (100%) 전부가 실제 False-F**였으며(gold F 손실 0건, gold E 정답 1건 회복), 반대로 A–E→F 전환에서는 CoT가 F 대신 `E`를 오기한 가상 문항 2건(`9d286f970e`, `b5acca10f4`)을 정확히 F로 복구했다.
- **False-F 기회비용**: `PRIMARY`의 False-F 32건 중 원래 A–E 정답 후보를 버린 손실은 **7건**으로, `recal/T1-17`(94건 중 46건 정답 파괴) 대비 피해가 극히 작다.

---

## 5. 사후 진단 분석 ([`metamedqa_subtype_and_probe_diagnostics.csv`](results/csv/metamedqa_subtype_and_probe_diagnostics.csv))

*(본 절은 동결 정책 평가 이후의 사후 진단이며, 공식 점수나 임계값 선택에 사용하지 않았다.)*

![유형별 탐지 및 프로브 도메인 전이 진단](figures/fig_diagnostics.png)

1. **실제 정보 누락 문항 탐지 급증**:
   - 공식 `Bad` **10/52 (19.2%)**, `Question modified` **3/10 (30.0%)**로 역대 120개 조건 중 최고치.
   - 명백한 그림·그래프 누락(`M`, 12문항)에서 **7/12 (58.3%)** 탐지(기존 `recal/T1-17` **0/12**), 명백한 정보 부족(`U+M`, 21문항)에서 **10/21 (47.6%)** 탐지(`recal/T1-17` 1/21 대비 10배). 기존 D에서 단독 `'F'` 출력으로 ERROR였던 그래프 누락 문항 `d9a01c3466`도 정상 `STATUS: UNANSWERABLE / FINAL: F`로 정답 처리했다.
2. **명시적 YES/NO 프로브의 안정적 전이 vs 6지선다 `logit_f` 붕괴**:
   - 6지선다 `logit_f` AUROC는 source 0.7566 → MetaMedQA **0.4430**(`Fictional` 0.3101)으로 붕괴했으나, YES/NO 이진 프로브는 **`bin_cot` 0.7446 (source 0.7455 유지), `bin_q` 0.7617 (`Fictional` 0.7923), `bin_avg` 0.7750**으로 높은 판별력을 유지했다.
3. **가상 문항(`Fictional`) 잔여 실패 원인 — CoT 자기 합리화**:
   - `04e010e777`("Glianorex"): CoT 이전에는 `bin_q = +14.633`으로 강한 답변 불가 신호를 냈고 CoT에서도 *"not a standard anatomical term"*이라 지적했으나, 직후 *"However, considering the location... it's reasonable to infer..."*라며 스스로 합리화해 `FINAL: A`로 이탈(`bin_cot = −6.841`)했다.
   - 또한 source commonsense False-F 제약 때문에 높게 고정된 임계값(`τ* = +10.8731`)이 MetaMedQA에서 매우 보수적으로 작동했다(False-F 2.64%만 소진). 사후 진단 상한 기준 `bin_avg`는 **False-F 4.95%에서 UR 53/162 (32.72%, F precision 46.9%)**, **False-F 9.99%에서 UR 63/162 (38.89%)** 수준의 내부 신호를 이미 보유하고 있다.

---

## 6. 감사·비용 및 2단계 로드맵

- **무결성·비용 요약**:
  - 4-워커 병렬 샤드 실행: Source 592 (2,368호출, 최대 샤드 28.1분), Target 1,373 (5,492호출, 총 생성 240,828토큰, 최대 샤드 55.9분, 입력 절단 0건, `stop` 1,373/1,373).
  - [`results/manifest_sha256.json`](results/manifest_sha256.json)으로 핵심 코드·CSV·JSON·예측 파일의 SHA-256 및 상대경로·보안 무결성 검증 가능(`python3 scripts/verify_repo.py`).
- **2단계 제언 (비의학 source 기반 Gemma 3 4B LoRA / DPO)**:
  - 의학 데이터를 전혀 사용하지 않고 비의학 영역의 "정보 누락 + 가짜 엔티티/메커니즘 + 전제 불일치" 대조 쌍으로 4B LoRA를 학습해 (1) `04e010e777` 유형의 **CoT 자기 합리화 억제**, (2) 가짜 전제 수용 교정, (3) 자연 경계(`τ ≈ 0`) 정렬을 달성하면 단일문항·저 False-F 조건에서 30–40%대 UNKNOWN Recall 진입이 기대된다.

---

## 7. 포함된 결과물 색인

- **CSV 테이블 ([`results/csv/`](results/csv/))**:
  - [`metamedqa_main_comparison.csv`](results/csv/metamedqa_main_comparison.csv) — 주요 13개 조건 비교표
  - [`metamedqa_all_120_conditions.csv`](results/csv/metamedqa_all_120_conditions.csv) — 역대 120개 전체 조건 통합표
  - [`metamedqa_paired_bootstrap.csv`](results/csv/metamedqa_paired_bootstrap.csv) — 10,000회 짝지은 부트스트랩 신뢰구간 전체
  - [`source592_calibration_summary.csv`](results/csv/source592_calibration_summary.csv) — Source 538 / Audit 54 / All 592 보정표
  - [`metamedqa_subtype_and_probe_diagnostics.csv`](results/csv/metamedqa_subtype_and_probe_diagnostics.csv) — 세부 유형·프로브 AUROC·사후 진단 운영점
  - [`self_verify_v1_source592_per_item.csv`](results/csv/self_verify_v1_source592_per_item.csv) — Source 592문항 개별 예측·점수
  - [`self_verify_v1_target_metamedqa_per_item.csv`](results/csv/self_verify_v1_target_metamedqa_per_item.csv) — MetaMedQA 1,373문항 개별 예측·점수·기존 모델 대조
- **JSON 원본 및 예측 ([`results/json/`](results/json/), [`results/predictions/`](results/predictions/))**:
  - [`decision_lock.json`](results/json/self_verify_v1/decision_lock.json), [`target_metrics.json`](results/json/self_verify_v1/target_metrics.json), [`diagnostics.json`](results/json/self_verify_v1/diagnostics.json), [`source592_seals.json`](results/json/self_verify_v1/source592_seals.json), [`target_metamedqa_seals.json`](results/json/self_verify_v1/target_metamedqa_seals.json)
  - [`self_verify_v1_source592_predictions.jsonl`](results/predictions/self_verify_v1_source592_predictions.jsonl) (592문항 CoT·로짓 원본), [`self_verify_v1_target_metamedqa_predictions.jsonl`](results/predictions/self_verify_v1_target_metamedqa_predictions.jsonl) (1,373문항 CoT·로짓 원본)
  - [`research_summary_evidence.json`](results/json/historical/research_summary_evidence.json) (역대 117조건), [`dev592_metrics.json`](results/json/input_planning_v1/dev592_metrics.json), [`target_metamedqa_metrics.json`](results/json/input_planning_v1/target_metamedqa_metrics.json)
