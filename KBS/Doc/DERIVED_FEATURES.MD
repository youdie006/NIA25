# 파생 변수 정의 (F1 기준)

주파수 원본 512개(10HZ~5120HZ, 0HZ 제외) 외에 추가되는 34개 파생/메타 컬럼 설명입니다.

## 최대/피크 기반
- `max_amp`: 행별 주파수 진폭 최댓값.
- `max_freq`: 최댓값이 발생한 주파수(Hz).
- `mean_top1`, `mean_top3`, `mean_top5`, `mean_top10`: 상위 k개 진폭의 평균.
- `amp_ratio_top1_to_top10`: `max_amp / (mean_top10 + eps)` (피크 대비 상위 평균 비율).

## 밴드 통계 (mean/max/std)
- 정의된 밴드:
  - `band_220_280` (220~280Hz 핵심 저주파)
  - `band_740_780` (중고주파 피크 영역)
  - `band_3700_3800` (감쇠 영역)
  - `band_low` (0~500Hz), `band_mid` (510~1500Hz), `band_high` (1510~5120Hz)
- 각 밴드에 대해 생성되는 컬럼:
  - `band_mean_<band>`, `band_max_<band>`, `band_std_<band>`
  - 예시: `band_mean_band_220_280`, `band_max_band_mid`, `band_std_band_high`.

## 비율
- `ratio_low_high`: `band_mean_band_220_280 / (band_mean_band_3700_3800 + eps)`
- `ratio_low_mid`: `band_mean_band_220_280 / (band_mean_band_740_780 + eps)`

## 스펙트럼 모양
- `centroid`: 진폭 가중 평균 주파수(스펙트럼 중심).
- `bandwidth`: 스펙트럼 중심 주변의 분산 제곱근(집중도).
- `slope`: 주파수 vs log(진폭) 선형회귀 기울기(저주파 집중/고주파 감소 방향성).

## 날짜/메타
- `days_from_start`: 최소 날짜 대비 경과 일수.
- `month`: 월(1~12).
- `leaktype_enc`: 누수 유형 라벨 인코딩.
- `num_freq_na`: 행별 주파수 결측 개수(P2/P3에서만 존재).

## 요약
- 파생/메타 컬럼 수: 34개.
- 원본 주파수 512개와 합쳐 총 546개 컬럼(F1 사용 시).
- F0: 주파수 raw만, F2: 파생/메타만.
