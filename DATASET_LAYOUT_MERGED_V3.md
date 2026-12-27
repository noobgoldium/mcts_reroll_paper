# merged_v3 데이터 계약 및 실행 경로

> 저장 경로 이름 `merged_v3/`는 유지한다. 현재 raw CSV 계약은 schema v4이며, Parquet 출력 디렉터리 `parquet_v3/`도 metadata v4를 사용한다.

## 단일 기준 저장소

모든 신규 원본 데이터는 동일 Hugging Face dataset repository의 `merged_v3/` 아래에 저장한다.

```text
merged_v3/
  general/       # mcts_engine.cpp 일반 MCTS trajectories
  fixed/         # mcts_fixed_slots.cpp fixed_1 / fixed_2 trajectories
  q1_compare/    # Q1-A / Q1-B paired policy experiment
  _meta/         # schema version, run ID, SHA-256, file inventory
```

`merged_v2`는 보존용 과거 데이터다. v2 원본에는 light-session latch, light-dough remaining-at-switch, 슬롯별 match-x 등 v3 분석에 필요한 필드가 없으므로 v3으로 가장하거나 자동 변환하지 않는다. 모든 신규 병합 데이터의 consumer는 `download_from_hf.py`를 통과해야 하며, 이 downloader는 `merged_v3/` 이외 경로를 거부한다.

## 데이터 종류와 파일 형식

| kind | 원본 생성기 | 병합 파일 예시 | 검증 |
|---|---|---|---|
| general | `mcts_engine.cpp` | `biscuit_tier_0_goal_0_merged.csv` | `GENERAL_HEADER` |
| fixed | `mcts_fixed_slots.cpp` | `fixed_1_tier_0_goal_0.csv`, `fixed_2_tier_0_goal_0.csv` | `FIXED_HEADER` |
| q1_compare | `mcts_engine.cpp --q1_compare` | `q1_policy_tier_0_goal_0_merged.csv` | `Q1_COMPARE_HEADER` |

헤더 순서까지 `mcts_csv_schema.py`의 계약과 정확히 일치해야 한다. 추가·누락·중복 컬럼을 허용하지 않는다. 병합 후 manifest에 schema version, source run ID, 컬럼 목록, 파일 크기, SHA-256을 기록한다. SHA-256 계산은 스트리밍 방식이다.

## GitHub Actions 경로

1. `MCTS Matrix Simulation`은 일반 trajectory 또는 Q1 paired 비교의 청크 CSV를 생성한다.
2. `Initial-Match Policy Comparison`은 fixed_1/fixed_2 청크 CSV를 생성한다.
3. `MCTS CSV Merge → merged_v3`는 선택한 생성 run의 artifact를 받아 정확한 종류별 병합기를 실행한다.
4. 병합 결과와 manifest를 HF_TOKEN으로 같은 Hugging Face dataset repository의 `merged_v3/<kind>/` 및 `merged_v3/_meta/`에 업로드한다.
5. `train-policy.yml`과 `train-policy-slot.yml`은 merged_v3 원본만 다운로드해 `parquet_v3/`를 만든다.
6. Q1/Q2 분석 Actions도 merged_v3 원본만 다운로드한다.
7. 진단 Actions는 새 학습 run의 Parquet artifact를 검사하고, schema metadata가 v4가 아니면 거부한다.

## Parquet 출력 디렉터리 및 schema v4

기존 호환 경로 이름인 `parquet_v3/`는 유지하지만, 이번 보상 필드 추가로 Parquet metadata의 schema version은 v4가 된다. `preprocess.py`는 tier별로 다음 파일을 만든다.

- `baseline_t0.parquet` ... `baseline_t4.parquet`
- `fixed_1_t0.parquet` ... `fixed_1_t4.parquet`
- `fixed_2_t0.parquet` ... `fixed_2_t4.parquet`

Parquet metadata:
- `mcts_csv_schema_version=b"4"`
- `parquet_schema_version=b"4"`

세션 상태(`light_session_active`), 전환 시점의 잔여 빛도우(`bl_remaining_at_switch`), 슬롯별 빛도우 매칭 소비 시점(`slotN_match_x`), 고정 슬롯 마스크(`fixed_slot_mask`), 연속 목표 품질 진행도(`goal_quality_progress`)를 유지한다. 학습 및 진단 코드는 metadata가 없는 v2/legacy Parquet를 v3으로 오인하지 않는다.

## 운영 전제

- 저장소의 Git LFS를 신규 merged data 저장소로 사용하지 않는다.
- HF dataset repo ID는 기존 `Noobgoldium/mcts-reroll-paper`를 기본값으로 사용한다.
- GitHub repository secret `HF_TOKEN`에는 해당 HF dataset에 업로드 권한이 있어야 한다.
- 이 브랜치에서는 병합·다운로드·전처리·학습·Q1/Q2 분석을 위한 경로와 검증기를 구현했다. 실제 HF 업로드는 새 생성 청크 artifact가 준비된 후 `MCTS CSV Merge → merged_v3`를 실행해야 한다.
