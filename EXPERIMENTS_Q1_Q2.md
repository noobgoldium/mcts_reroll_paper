# Q1 / Q2 실험 실행 안내

## Q1: 일반도우 → 빛도우 전환 시점 비교

### 정책 정의

- **Q1-A**: 목표 옵션 매칭 슬롯이 1개 이상이면 빛도우로 전환한다.
- **Q1-B**: 목표 옵션 매칭 슬롯이 2개 이상이면 빛도우로 전환한다.
- 매칭 슬롯이 0개이면 빛도우를 사용할 수 없으므로 일반도우를 사용한다.
- Q1-B는 매칭 슬롯이 1개일 때 일반도우를 계속 사용한다. 이때 일반도우가 기존 매칭 슬롯을 잃게 만들 수도 있으며, 이는 비교하려는 정책 차이의 일부다.
- 빛도우는 매칭되지 않은 슬롯 중 하나를 균등 무작위로 선택한다. 매칭 슬롯은 보존한다.
- 목표 달성 또는 합법적 행동이 없어질 때 종료한다. 성공 여부와 자원 소모량은 별도 결과로 기록한다.
- 일반도우가 목표 전환 임계값에 도달하기 전에 고갈되면 빛도우가 합법적인 경우 강제 전환한다. CSV의 `switch_reason=1`이 이 경우다. `switch_reason=0`은 목표 매칭 임계값에 따른 전환이다.

두 정책은 같은 `biscuit_id`의 동일 초기 비스킷을 사용한다. 정책별 난수 스트림은 분리하지만 seed와 biscuit ID로 결정되므로 재현 가능하다. Q1 실행은 CPU worker에 병렬 분배하며 CSV는 biscuit ID 순서로 기록한다.

### 부분 달성 점수 및 과거 데이터 호환

MCTS 보상 v2는 **정확한 목표 매칭 진행도**와 **요구 티어까지의 연속 품질 진행도**를 분리한다.

- `progress`: 기존과 동일하게 정확히 요구 티어를 만족한 슬롯 수 / 전체 요구 슬롯 수다. Q1 통계와 학습 피처의 기존 의미를 보존한다.
- `goal_quality_progress`: 목표 옵션과 같은 속성을 가진 슬롯의 값을 정규화하고, 해당 옵션이 요구 티어 경계에 얼마나 가까운지 0~1로 계산한다. 여러 요구 줄이 같은 옵션이면 서로 다른 물리 슬롯에만 점수를 부여하는 최대 가중 일대일 매칭을 사용한다.
- 티어 경계는 기존 `get_tier()`와 동일한 정규화 값 0%, 50%, 75%, 90%, 99%를 사용한다. 예를 들어 tier 4 목표에서 같은 옵션이 정규화 값 45%라면 해당 요구 줄은 0.5의 부분 점수를 얻는다. 다른 옵션은 부분 점수를 얻지 않는다.

새 엔진의 보상식은 다음과 같다.

```
goal_quality_reward = 8.0 * goal_quality_progress
completion_bonus    = 1.0 if exact goal achieved else 0.0
score_bonus         = 0.1 * clamp(biscuit_score / 200.0, 0.0, 1.0)
mcts_reward         = goal_quality_reward + completion_bonus + score_bonus
```

`goal_quality_progress`는 rollout, backpropagation, 그리고 빛도우 save/restore/confirm의 상태 비교에 동일하게 쓰이는 `compute_reward()`에서 계산된다. 정확한 달성 여부는 별도의 `goal_achieved` 0/1로 유지한다.

원시 CSV에는 기존 `progress`와 새 `goal_quality_progress`가 모두 저장된다. 새 데이터는 reward_version=2, 새 열이 없는 과거 CSV는 reward_version=1로 분석한다. 동일 출처·tier·goal의 Q1 집계에 두 보상 버전이 섞이면 분석을 중단한다. Q1 결과는 `goal_progress_mean`과 `goal_quality_progress_mean`을 각각 제공하며, 두 번째 품질 진행도 그래프는 `q1_quality_progress_plot.png`로 저장한다. 기존 v1 데이터는 원래 보상식으로만 재구성하므로 과거 결과를 새 보상식으로 잘못 해석하지 않는다.

이 변화는 모델 입력 열을 강제로 바꾸지 않는다. 새 품질 진행도는 Parquet v4에 보존되지만 기존 슬롯 정책 네트워크의 `CONT_COLS`에는 추가하지 않아 체크포인트 입력 차원을 유지한다.

paired `q1_compare` CSV에는 결정 상태별 `progress`는 없지만 최종 슬롯의 `final_optN/final_valN`이 보존되어 있다. 분석기는 C++의 목표 정의와 옵션 티어 구간을 그대로 적용해 최종 진행도를 다시 계산한다. 따라서 관측 경로 분석과 Q1-A/B paired 분석 모두 기존 파일만으로 부분 점수를 복구할 수 있다.

### Raw CSV 및 Parquet schema v4

저장 경로 이름 `merged_v3/`와 `parquet_v3/`는 기존 자동화와의 호환성을 위해 유지한다. 다만 새 raw CSV는 `goal_quality_progress`가 추가된 schema v4이며, Parquet metadata도 v4를 사용한다. MLP 및 슬롯 정책 로더는 Parquet v4를 요구하므로 기존 v3 Parquet 파일은 새 raw CSV를 전처리해 다시 만들어야 한다.

### MCTS 경로 완료 여부

- `terminal_reason=0`: 일반 결정 상태, `1`: 자발적 종료, `2`: 더 진행할 합법 행동 없음, `3`: 미확장 탐색 가지, 합법 continuation 미방문 상태에서의 STOP, 또는 추출 깊이 제한으로 인한 검열(censored) 경로다.
- Q1 성과 지표는 `terminal_reason=1/2` 중 완료가 확인된 경로만 집계한다. `terminal_reason=1`은 직전 STOP 결정에서 STOP 자체가 방문되고 모든 합법 continuation도 1회 이상 방문된 경우에만 완료로 인정한다. 과거 CSV도 `legal_mask`와 `visits_*`로 이 조건을 재검사한다.
- 0/3 경로와 미탐색 대안이 남은 STOP 경로는 실패가 아니라 미완료로 분류하며 `observed_biscuit_count`, `incomplete_count`, `underexplored_stop_count`, `completion_rate`로 별도 표시한다.
- 과거 CSV에서 마지막 행의 `terminal_reason=0`이면 진행도는 마지막 관측 상태일 뿐 최종 성과가 아니다. 이후 행동을 기존 CSV만으로 복원할 수는 없다.

### fixed_1 고정 슬롯 무결성

과거 `mcts_fixed_slots.cpp`는 `fixed_slot_mask`를 CSV에 기록했지만 일반도우 리롤 시 이를 적용하지 않아 MCTS 내부 시뮬레이션에서도 고정 슬롯이 바뀔 수 있었다. 엔진은 이제 일반도우에서도 mask가 켜진 슬롯을 보존하고, 새 CSV에는 `fixed_slot_policy_version=1`을 기록한다. Q1 분석기는 이 표식이 없는 구버전 파일 전체를 제외한다. 새 버전 데이터에서는 대표 경로의 고정 슬롯 옵션/값도 경로 내내 유지됐는지 추가 검사한다. 구버전 fixed_1 결과는 경로가 우연히 보존된 것처럼 보여도 Q 추정이 오염됐을 수 있으므로 재생성해야 한다. fixed_2는 일반도우를 전혀 사용하지 않아 이 결함의 영향을 받지 않으므로 Q2/Parquet 경로에서만 구버전 읽기를 명시적으로 허용한다.

이 변경은 MCTS의 보상식을 바꾸지 않는다. 기존 CSV의 진행도와 행동 방문 기록은 활용하되, 탐색 중간에 잘린 경로와 잘못된 고정 슬롯 표본을 최종 성과로 오인하지 않도록 한다.

### 직접 실행

```bash
g++-14 -O3 -march=native -flto -funroll-loops -pipe -std=c++26 -pthread mcts_engine.cpp -o mcts_engine

./mcts_engine \
  --tier 0 --goal 0 \
  --n_starts 100000 --id_start 0 --id_end 100000 \
  --seed 20261123 --q1_compare \
  --q1_out out/q1_policy_tier_0_goal_0.csv

python q1_policy_analysis.py out/q1_policy_tier_0_goal_0.csv \
  --bootstrap 10000 --output out/q1_summary.csv
```

분석 결과에는 두 정책의 성공률, paired 성공률 차이의 95% bootstrap CI, exact McNemar p-value, 일반도우/빛도우 소비량과 리롤 횟수 및 최종 점수의 paired 차이가 포함된다.

### GitHub Actions의 MCTS 탐색 예산

`MCTS Matrix Simulation`에는 `n_sim` 입력이 추가되었고 기본값은 500이다. 기존 재현성을 위해 기본값은 유지한다. 새 경로 추출은 이 값에 맞춰 `n_sim + 1`단계까지 수행하므로 과거의 고정 200단계 잘림은 없다. 탐색 예산을 늘리면 비스킷당 계산량도 거의 비례해 증가하므로, 전체 tier/goal/청크를 다시 돌리기 전에 작은 파일럿에서 500 → 1,000 → 2,000 순으로 완료 경로 비율과 자원 소비를 확인한다. `n_sim`은 `experiment=mcts`에만 적용되고, 직접 정책 시뮬레이션인 `q1_compare`에는 적용되지 않는다.

### GitHub Actions

`MCTS Matrix Simulation` workflow_dispatch에서 `experiment=q1_compare`를 선택한다. 나머지 tier/goals/chunks/chunk_size/seed 설정은 기존 매트릭스 실행과 같다. 각 matrix artifact에는 해당 청크의 Q1 paired CSV가 들어간다. 모든 CSV를 한 디렉터리에 모은 뒤 `q1_policy_analysis.py`에 전달한다.

## Q2: 슬롯별 빛도우 매칭 점수와 Feynman 기준 비교

### 분석 대상과 이벤트 정의

Q2의 분석 단위는 비스킷 전체의 `ACTION_STOP`이 아니라 **각 슬롯이 목표 조건을 만족해 빛도우 리롤 대상에서 잠기는 순간**이다.

새 raw schema v4 엔진 CSV의 슬롯별 필드(`slotN_*`)를 long-form 이벤트 행으로 변환한다.

- `slotN_match_event=1`: 해당 decision row에서 슬롯 N이 unmatched → matched로 전환됨.
- `slotN_match_action=1..4`: 매칭을 발생시킨 빛도우 액션. 액션 ID는 대상 슬롯 번호 + 1이어야 한다.
- `slotN_match_action=0`: 일반도우가 만든 매칭 이벤트. 기록은 보존하지만 Q2 빛도우 곡선에서는 제외한다.
- `slotN_match_x`: 첫 빛도우 리롤 이후 누적 소비량 x. 첫 빛도우로 매칭된 이벤트는 x=1이다.
- `slotN_match_score`: `slot_contribution()`으로 계산한 해당 슬롯의 원점수.
- `slotN_opt_idx`: 옵션별 가중치를 확인해 점수를 정규화하는 데 사용한다.

빛도우 이벤트는 `match_action == slot + 1`, `x >= 0`, `slot_matched == 1`을 모두 만족해야 한다. 이 조건을 어기는 이벤트가 있으면 분석을 중단해 엔진 기록 오류를 숨기지 않는다.

### 점수와 Feynman 기준의 대응

옵션마다 가중치가 다르므로 슬롯 기여 점수의 고정 상한 50으로 나누지 않는다. 엔진의 옵션 가중치 배열을 사용해 다음처럼 정규화한다.

```
slot_score_ratio = slot_match_score / (option_weight[opt_idx] * 10)
n_remaining      = bl_remaining_at_switch - slot_match_x
t_n              = sqrt(n_remaining) / (sqrt(n_remaining) + 1)
```

`slot_score_ratio`는 0~1 범위의 슬롯 품질 척도다. `t_n`은 잔여 빛도우 수에 대응시킨 Feynman 비교 기준이다. 이는 서로 다른 문제를 비교하기 위한 조작적 대응이며, 두 문제가 같은 수학적 문제라는 주장은 아니다.

곡선은 두 관점으로 만든다.

1. **소비량 x 기준:** 빛도우를 x개 소비했을 때 잠긴 슬롯의 평균 정규화 점수와 그 시점의 평균 Feynman 기준.
2. **잔여량 n 기준:** 빛도우가 n개 남았을 때 잠긴 슬롯의 평균 정규화 점수와 Feynman 기준.

각 곡선은 전체 슬롯 통합과 슬롯별 결과를 모두 출력한다. 같은 biscuit episode에서 같은 지점에 여러 이벤트가 있으면 먼저 episode 평균으로 축약한 뒤 episode 단위 bootstrap을 수행해, 이벤트가 많은 비스킷이 CI를 과도하게 지배하지 않게 한다.

### 중요한 해석 제한

- `extract_records()`는 MCTS가 탐색한 모든 trajectory를 CSV에 저장하지 않는다. 대표 best-action 경로를 확률적으로 재생성한 경로에 이벤트를 기록한다. 따라서 결과는 **MCTS 대표 정책 경로에서 관측된 슬롯 매칭 표본**이며, 전체 탐색의 모든 리롤 표본이 아니다.
- 이 분석은 목표 조건을 만족해 잠긴 슬롯의 점수 분포를 기술한다. 모든 가능한 리롤에서의 최적 중단 경계나 인과 효과를 직접 추정하는 것은 아니다.
- Feynman 기준은 비교선이지 정답선이 아니다. 관측 곡선이 기준선과 비슷하더라도 수학적 수렴을 입증했다고 표현하지 않는다.
- `meets_min_episodes=False`인 점은 해당 지점의 독립 episode 수가 부족하다는 뜻이다. 탐색적 결과로만 보고하고 확정적인 곡선 해석에 사용하지 않는다.
- 일반도우로 매칭된 이벤트는 기록되지만 Q2 빛도우 분석에서 제외된다. 일반도우가 매칭을 풀었다가 다시 매칭하는 경우도 이벤트 기록의 의미를 보존한다.

### 실행

새 87열 엔진으로 생성한 `biscuit_tier_*.csv` 파일을 한 디렉터리에 모은다. 이전 50열 CSV와 섞지 않는다.

```bash
python q2_regression.py \
  --csv-dir path/to/mcts_csvs \
  --bootstrap 2000 \
  --min-episodes-per-point 20 \
  --output-prefix out/q2
```

생성 파일:

- `q2_slot_events.csv`: 검증을 통과한 빛도우 슬롯 이벤트 원자료(long format).
- `q2_curve_by_spent.csv`: x별 전체 슬롯 통합 곡선.
- `q2_curve_by_spent_and_slot.csv`: x 및 슬롯별 곡선.
- `q2_curve_by_remaining.csv`: 잔여 빛도우 수 n별 전체 슬롯 통합 곡선.
- `q2_curve_by_remaining_and_slot.csv`: 잔여량 및 슬롯별 곡선.

요약 CSV에는 이벤트 수, 독립 episode 수, 평균 정규화 슬롯 점수, Feynman 기준, 두 값의 차이, episode bootstrap 95% CI 및 최소 episode 수 충족 여부가 포함된다. 표본이 적은 지점도 CSV에 남기되 `meets_min_episodes`로 구분한다.

## 검증 범위와 실제 연구 데이터 구분

CI에서는 Q1의 paired output과 재실행 결정론성, Q1 통계 분석, Q2 회귀/cluster bootstrap을 소규모 표본과 합성 데이터로 검증한다. 합성 Q2 데이터에서 얻은 수치는 분석 코드 검증용일 뿐, 연구 결과로 인용하면 안 된다. 실제 Q1/Q2 결과는 실험용 전체 CSV 생성 후 산출해야 한다.


## Q1/Q2 분석 CSV 계약 및 그래프 규약 (schema v2)

분석 결과 CSV는 `analysis_io.py`의 공통 writer를 사용한다.

- 모든 Q1/Q2 요약 CSV는 `schema_version=2`를 첫 번째 컬럼으로 기록한다.
- 파일은 UTF-8 CSV, 헤더 포함, pandas index 미포함, 소수점 출력은 유효숫자 10자리로 통일한다.
- plot_results.py는 필수 열, 값 범위, 그룹 키의 중복 여부를 확인한 뒤 그림을 만든다. 잘못된 입력을 조용히 합치지 않고 오류로 중단한다.

### Q1 그룹 식별

- 주 관측 분석의 입력 출처는 `general`과 `fixed_1`만 허용한다. `fixed_2`는 Q1에서 제외한다.
- `matched_at_switch=1` 또는 `2`인 실제 전환 표본만 Q1-A/Q1-B 관측 그룹에 반영한다. `-1`은 무전환으로 제외하며, 3개 이상에서 시작한 표본도 1매칭 대 2매칭 비교 범위 밖이므로 제외 건수만 기록한다.
- `comparison_group`은 `general_switch_1`, `general_switch_2`, `fixed_1_switch_1`, `fixed_1_switch_2`로 구분한다. 두 출처를 무작정 합산하지 않고 출처별로 비교한다.
- `success_rate`는 실제 완료 경로의 마지막 상태에서 목표를 달성한 비율이고, `goal_progress_mean`은 완료 경로 마지막 상태의 목표 슬롯 매칭 비율 평균(0~1)이다. `underexplored_stop_count`는 STOP을 골랐으나 합법 continuation 중 방문하지 않은 행동이 남았던 경로 수다. fixed_1 mask 위반 표본은 집계 전에 제외한다. `best_goal_progress_mean`은 비스킷 경로에서 관측된 최고 진행도 평균이다. `mcts_reward_mean`은 엔진의 `compute_reward()` 식을 기존 CSV의 `progress`와 `biscuit_score`로 재구성한 값이다.
- Q1 성공률 그래프와 별도로 `q1_progress_plot.png`를 생성해 부분 목표 달성도를 표시한다. paired Q1 차이 CSV에도 목표 진행도와 재구성 보상 차이의 paired bootstrap CI를 기록한다.
- 별도 paired `q1_compare` 분석은 동일 초기 비스킷 쌍 중 Q1-A와 Q1-B 양쪽 모두 실제 빛도우 전환이 발생한 쌍만 분석한다. 한쪽이라도 전환하지 않은 쌍은 제외 건수로 보고한다.
- 그래프의 집계 키는 `goal_id × resource_tier × comparison_group`이다. 같은 키가 두 번 나오면 그래프를 그리지 않고 오류를 낸다.

### Q2 그룹 식별 및 표시

- 곡선 집계 키에 `source`를 포함한다. 값은 `general`, `fixed_1`, `fixed_2`이며 서로 다른 실험 결과를 하나의 선으로 합치지 않는다.
- Q2 curve CSV는 곡선 종류에 따라 독립 축을 하나만 가진다. 소비량 기준은 `source × resource_tier × goal_id × x_light_spent`, 잔여량 기준은 `source × resource_tier × goal_id × n_light_remaining`이다. 슬롯별 곡선은 각 키에 `slot`을 추가한다. 두 축을 하나의 요약 행에 동시에 넣지 않는다.
- `curve_by_spent`의 Feynman 비교값은 해당 소비량 지점에서 관측된 이벤트들의 평균 잔여량 기준값이다. `sqrt(n)/(sqrt(n)+1)`의 폐쇄형 기준선은 잔여량 축에서만 직접 그린다.
- 구버전 CSV에 `source`가 없으면 읽기 호환을 위해 `combined_legacy`로 표시한다. 이 결과를 특정 실험군의 순수 결과로 간주하지 않는다.
- 그래프는 관측된 잔여 자원 지점과 episode-bootstrap 95% CI를 점/오차 막대로 표시한다. 서로 멀리 떨어진 관측 지점을 선으로 연결해 관측되지 않은 구간까지 연속 추세처럼 보이게 하지 않는다.
- 색상은 자원 tier, 마커 모양은 source, 마커 채움 여부는 최소 episode 수 충족 여부를 나타낸다.
- CSV의 `mean_feynman_reference`가 `sqrt(n)/(sqrt(n)+1)`과 일치하는지 plot 단계에서 검증한다.

CI 검증은 합성 데이터로 스키마 호환성, 실험군 분리, 중복 키 차단, 기준선 일관성 및 PNG 생성 여부를 검사한다. 합성 데이터는 연구 결과가 아니다.
