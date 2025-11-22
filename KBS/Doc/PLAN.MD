# 1. 지금까지 데이터에서 보이는 핵심 구조 정리

## 1-1. 기본 구조

**train:** `35,192 × 516`

- `ldate` (int, `YYYYMMDD`)
- `leaktype` (object, 일부 `NaN`)
- `llevel` (int, 타깃)
- `0HZ` ~ `5120HZ` (513개, float)

**test:** `7,820 × 516`

- `id`
- `ldate`, `leaktype`
- `0HZ` ~ `5120HZ` (513개, int)

**메모**

- 모델링 시에는 train/test 모두 **주파수 컬럼을 float로 통일**하는 게 안전.

---

## 1-2. 타깃 `llevel` EDA 포인트

- 범위: `114 ~ 1653`
- 평균: 약 `447`
- 표준편차: 약 `241`
- 분포: 약간 우측으로 긴 꼬리(오른쪽 skew)
- `log1p` 변환 시 분포가 많이 안정됨 → 거의 대칭에 가까운 느낌

**전략**

- 기본 모델:  
  - `llevel` 그대로 예측
- 서브 모델/실험:
  - `y = log1p(llevel)` 예측 후 `expm1` 역변환해서 제출값 생성
  - 큰 값의 오차를 상대적으로 덜 민감하게 만들고 싶을 때 유리

---

## 1-3. `leaktype` EDA 포인트

**분포 (train)**

- `normal`: 10,524
- `out`: 9,376
- `in`: 7,057
- `other`: 3,752
- `noise`: 2,674
- `NaN`: 1,809 (약 5.1%)

**타입별 `llevel` 평균**

- `normal`: 275
- `in`: 505
- `out`: 528
- `other`: 520
- `noise`: 586
- `leaktype NaN`: 440

→ `leaktype`은 타깃과 **강한 관계**  
(특히 `normal` vs 나머지가 확실히 다르고, `noise`가 가장 큼)

**전략**

- 전처리
  - `NaN → 'unknown'` 카테고리 추가
- 인코딩
  - 트리 모델 기준
    - LightGBM / XGBoost: label encoding 후 categorical로 처리 or one-hot
    - CatBoost: 그대로 카테고리로 넣기
- high-level 전략
  - baseline: 단순 label encoding
  - 성능 튜닝: CV 기반 target encoding(평균 `llevel`) 실험  
    - 단, **CV 내에서만 사용**해서 leakage 방지

---

## 1-4. `ldate` (날짜) EDA 포인트

- 범위: `2019-02-27 ~ 2021-02-10`
- `ldate (int)` vs `llevel` 상관계수 ≈ `0.17`
- 시간이 지날수록 누수 수준이 **조금 증가하는 경향**

**전략**

- 전처리
  - `ldate_int = ldate`
  - `ldate_dt = pd.to_datetime(ldate.astype(str))`
- 파생
  - `days_from_start = (ldate_dt - min(ldate_dt)).days` (연속 시간 피처)
  - 연/월/요일 파생 가능:
    - `year`, `month`, `dayofweek`
- CV 전략
  - 시간 순서 기반 CV  
    - `TimeSeriesSplit` / 날짜로 정렬 후 블록 나누기
  - train/test가 같은 기간 분포를 가지긴 하지만  
    시간 의존성이 조금 있으므로
    - **완전 랜덤 K-Fold**
    - **시간 기반 CV**  
    둘 다 비교해보는 게 안전

---

# 2. 주파수 스펙트럼 EDA에서 얻은 인사이트

## 2-1. 기본 구조 & 결측

- 주파수 컬럼: `0HZ ~ 5120HZ` (10Hz 간격, 513개)
- 각 컬럼당 결측 ≈ `1759개` (약 5%)
- 각 행에서 결측 개수:
  - 평균: 약 `25.6개`
  - 최소: `8`
  - 최대: `52`
- `num_freq_na` vs `llevel` 상관 ≈ `0.0003` → 거의 관계 없음
- `0HZ`는 `0` 또는 `NaN`만 존재 (유의미한 정보 X)

**전략**

- `0HZ`는:
  - 그냥 **드롭**하는 게 깔끔 (정보 없음 + 결측까지 존재)
- 나머지 주파수 결측:
  - 트리 모델:
    - 그대로 `NaN` 두고 모델의 **결측 처리 기능** 사용하는 게 가장 쉬움
  - 또는
    - 열 단위 중앙값/평균으로 채움  
      (train 통계로 fit → train/test 모두 transform)
- 결측 패턴 자체가 타깃과 관련이 없으므로
  - 굳이 `is_na` 피처를 여러 개 만들 필요는 없음
  - 다만, 전체 결측 개수 하나짜리 `num_freq_na` 정도는 넣어도 부담 없음

---

## 2-2. 타깃과 상관이 큰 주파수 대역

**단일 주파수와 `llevel` 상관계수 (상위)**

- `250HZ`: 0.42
- `240HZ`: 0.41
- `260HZ`: 0.39
- `270HZ`: 0.37
- `780HZ`: 0.37
- `750HZ`: 0.37
- `760HZ`: 0.37
- `280HZ`: 0.36
- `770HZ`: 0.36
- `230HZ`: 0.35

→ `240~280Hz` 대역이 핵심, `750~780Hz` 대역도 꽤 중요

**부(-) 상관이 큰 대역**

- `3730HZ`: -0.22
- `3720HZ`: -0.22
- `3710/3310/3740HZ`: 약 -0.22 근처

→ `3.7kHz` 부근은 `llevel`이 높을수록 amplitude가 줄어드는 패턴

---

## 2-3. “전체 스펙트럼 요약” 특징과 `llevel`의 관계

1) **최대 진폭 (row-wise max)**

- `max_amp = max(0~5120HZ)`
- `corr(max_amp, llevel) ≈ 0.93` ← 거의 직선 관계 수준

2) **상위 K개 진폭 평균**

- `top1`: 0.93
- `top3` 평균: 0.87
- `top5` 평균: 0.82
- `top10` 평균: 0.74

→ 스펙트럼에서 가장 큰 몇 개 피크의 크기만으로도  
  누수 수준을 상당히 잘 설명 가능

3) **특정 대역 평균**

- `220~280HZ` 대역 평균 (7개 주파수): corr ≈ 0.57
- `740~780HZ` 대역 평균: corr ≈ 0.41
- `3700~3800HZ` 대역 평균: corr ≈ -0.21

→ 특정 band들을 묶어서 `mean/max/std`를 만드는 게 의미 큼

4) **스펙트럼 모양(centroid, bandwidth)**

- 스펙트럼 중심 주파수(centroid) vs `llevel`: corr ≈ -0.68
- bandwidth(centroid 주변 분산) vs `llevel`: corr ≈ -0.63

→ `llevel`이 커질수록 에너지가 저주파 쪽으로 쏠리고,  
   스펙트럼이 더 좁고(집중) 있다는 의미

→ “모양”을 나타내는 feature(centroid, bandwidth, slope 등)가 꽤 강력할 수 있음

---

# 3. 데이터 전처리 계획 (정리)

실제 파이프라인 단위로 정리.

## 3-1. 공통 기본 전처리

### 타입 맞추기

- train, test 모두:
  - 주파수 컬럼(`0HZ~5120HZ`) → `float32` 또는 `float64`

### 불필요 컬럼 제거

- train: (없음)
- test:
  - `id`는 모델 입력에서는 제거  
    → 예측 후 submission에 다시 붙이기

### 결측 처리

- `leaktype`:  
  - `NaN → "unknown"`
- 주파수:
  - **전략 A (트리 모델용)**: 그대로 `NaN` 유지
  - **전략 B (다른 모델용 대비)**:
    - train 기준 열별 중앙값으로 채운 `SimpleImputer` fit 후, train/test에 동일 적용
- `0HZ`는 컬럼 자체를 **삭제**

---

## 3-2. 날짜 전처리/파생

- `ldate_int = ldate`
- `ldate_dt = pd.to_datetime(ldate.astype(str))`

**파생**

- `days_from_start`
- `year`, `month`, `dayofweek`
- 필요시 `is_weekend` 정도 추가 가능

다만 피처 수가 너무 많아지면 효과 미미할 수 있으므로:

- 우선:
  - `days_from_start`
  - `month`
- 이 두 개만 먼저 사용 → 모델 중요도 보고 나중에 추가/삭제

---

## 3-3. `leaktype` 인코딩 전략

### 1) 라벨 인코딩

- `{normal, in, out, other, noise, unknown} → 0~5` 등

### 2) 모델별 처리

- LightGBM:
  - `categorical_feature`로 지정
- CatBoost:
  - category 그대로 사용
- XGBoost:
  - one-hot 또는 leave-one-out target encoding 실험

### 3) 추가 파생 아이디어

- 각 `leaktype`별 평균 `llevel`을 사용한 target encoding:
  - `te_leaktype = E[llevel | leaktype]`
  - 단, **CV folding으로 leakage 방지**
- 각 `leaktype`별 평균 스펙트럼과의 거리:
  - `dist_to_mean_spectrum_leaktype = ||x_freq - mean_freq(leaktype)||`
  - 다소 무거우므로 **후반 feat**로 고려

---

# 4. 주파수 기반 파생변수 설계 (중요)

Raw 513개 주파수도 그대로 사용하는 것을 베이스로 두고,  
**핵심 정보를 압축한 요약 피처**를 여러 개 얹는 전략.

---

## 4-1. 전역 스펙트럼 요약 피처

각 row마다 생성:

- `max_amp` : 전체 주파수 중 최대 진폭
- `mean_top3_amp`, `mean_top5_amp`, `mean_top10_amp`
- `amp_ratio_top1_to_top10 = max_amp / (mean_top10_amp + eps)`
- `n_peaks_over_threshold`:
  - 예: `threshold = mean_amp + 1*std_amp`
  - 이 이상인 주파수 개수(피크 개수)
- `mean_amp`: 전체 평균
- `std_amp`: 전체 표준편차
- `max_amp / mean_amp` 같은 “피크 대비 평균” 비율

→ `total_energy(sum)`보다 이런 비율 피처가 더 유용할 가능성 큼

---

## 4-2. 주요 band 기반 피처

EDA에서 상관이 높았던 대역들을 묶어서 설계.

### (1) 물리적으로 의미 있어 보이는 band

- 저주파 중심 band:
  - `band_220_280 = mean(220~280HZ)`
- 중고주파 band:
  - `band_740_780 = mean(740~780HZ)`
- 감쇠 band:
  - `band_3700_3800 = mean(3700~3800HZ)`

**각 band별 피처**

- `bandX_mean`, `bandX_max`, `bandX_std`

**band끼리의 ratio**

- `ratio_low_mid = band_220_280 / (band_740_780 + eps)`
- `ratio_low_high = band_220_280 / (band_3700_3800 + eps)`

→ “저주파 에너지 vs 고주파 에너지 비율”이  
   `llevel`과 상당히 직선적인 관계를 가질 가능성이 높음

### (2) 균등 구간 band

- `0~5120Hz`를 예를 들어 **20개 구간**으로 나눔 (약 256Hz 단위)
- 각 band마다 `mean`, `max`, `std` 계산
  - → `20 × 3 = 60`개의 요약 특성

이걸로 “모양”을 어느 정도 캡처하고,  
**raw 513개도 같이 사용**.

---

## 4-3. 스펙트럼 모양 피처 (shape features)

- **spectral centroid**
  - `centroid = sum(freq * amp) / sum(amp)`
  - `corr ≈ -0.68`
- **spectral bandwidth**
  - 중심 주파수 주변의 분산의 제곱근
  - `corr ≈ -0.63`
- **slope**
  - `log(amp+1)` vs `freq`에 대해 선형회귀 기울기
  - 기울기가 음수 크면 저주파 쪽에 파워 집중
- **skewness / kurtosis**
  - 주파수축을 따라 amplitude 분포의 왜도/첨도

→ 다양한 leak 수준에서 스펙트럼이 어떻게 바뀌는지  
   소수의 피처로 잘 압축 가능.

---

## 4-4. 정규화된 스펙트럼 피처 (optional)

각 행에 대해:

- `amp_norm_by_max = amp / (max_amp + eps)`
- 또는 `amp_norm_by_sum = amp / (sum_amp + eps)`

- 정규화된 스펙트럼은 “모양만” 반영
- **원본 amplitude(절대 세기) + 모양(normalized shape)**를 둘 다 모델에 넣을 수 있음

단, 피처 수가 2배가 되므로:

- `513 raw + 513 normalized = 1,026개`
- 트리 모델도 돌릴 수는 있지만, 메모리/시간 고려 시:
  - 우선 “일부 대역만 normalized” 또는
  - “band 요약 피처만 normalized” 형태로 간략하게 가는 것을 추천

---

## 4-5. `leaktype`별 스펙트럼 차이 활용 (조금 고급)

EDA 상, `leaktype`별 평균 스펙트럼을 보면:

- 모두 `240~260Hz` 근처에 피크는 있지만
- amplitude 수준이 상당히 다름  
  (`noise > out/other/in > normal`)

**파생 아이디어**

- train에서 `leaktype`별 평균 스펙트럼 미리 계산
- 각 샘플에 대해:
  - `dist_to_mean_normal = ||x_freq - mean_normal||`
  - `dist_to_mean_noise`, …
  - 또는
  - `ratio_to_mean_normal = x_freq / (mean_normal + eps)`

→ 모든 주파수에 대해 만들면 너무 많으니,  
   **중요한 band(예: 220~280, 740~780 등)**만 ratio 계산

- 이런 피처는 **성능 튜닝 단계**에서 넣어볼 후보로 두고,
- baseline에서는 생략해도 무방

---

# 5. “모델링 전” EDA & 전처리/파생 전략 (최종 정리)

## 5-1. EDA로 추가 확인할 것

- `leaktype`별 `llevel` 분포:
  - 실제 히스토그램/박스플롯으로 확인
- `max_amp`, `band_220_280_mean`, `centroid` vs `llevel` 산점도
- train/test의 위 요약 피처 분포 비교:
  - distribution shift 없는지 재확인

---

## 5-2. 전처리 파이프라인 초안

1. 타입 정리
   - freq → float
2. `0HZ` 드롭
3. `leaktype NaN → "unknown"`
4. 결측치 전략
   - 트리 모델:
     - freq `NaN` 그대로 사용
   - (추가 모델 대비):
     - 중앙값 imputer fit 후 저장
5. 날짜 파생
   - `days_from_start`, `month`
6. `leaktype` label encoding

---

## 5-3. 파생변수 세트 v1 (baseline용)

- **전역**
  - `max_amp`
  - `mean_top3`, `mean_top5`, `mean_top10`
  - `max_amp / mean_amp`
- **band**
  - `band_220_280_mean/max/std`
  - `band_740_780_mean/max/std`
  - `band_3700_3800_mean/max/std`
  - `ratio_low_mid`, `ratio_low_high`
- **shape**
  - `centroid`, `bandwidth`, `slope`
- **날짜**
  - `days_from_start`, `month`
- **카테고리**
  - encoded `leaktype`
  - (나중에 target encoding 후보)
- **raw 주파수**
  - `0HZ` 제외한 raw 512개 주파수

---

## 5-4. 파생변수 세트 v2 (성능 튜닝 단계)

- 균등 20개 band의 `mean/max/std` (총 60개)
- normalized band features
- `leaktype`별 mean spectrum 기반 distance/ratio feature
- log-transform된 amplitude 사용한 별도 모델 / stacking
