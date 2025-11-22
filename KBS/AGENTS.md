# Repository Guidelines

## Project Structure & Module Organization
- Scope: Track1 상수관로 진동/음향 회귀 예측 (`llevel` 타깃).
- Raw data: `Data/track1_train.csv`, `Data/track1_test.csv` (read-only). Derived artifacts → `Data/processed/` (not tracked unless small CSVs).
- Docs: `Doc/Object.MD`(트랙 개요), `Doc/EDA.MD`(결측·분포·파생 아이디어), `Doc/PLAN.MD`(모델링 전략). Align code/notes with these.
- Code: reusable functions in `model.py`; exploratory work in `model.ipynb` then backport. Keep CLI entry points inside `model.py`.

## Environment, Build, and Run
- Preferred env: conda `dl` (`conda run -n dl <cmd>`). If not available, fall back to Python 3.10+ venv.
- Install deps (no lockfile yet): `pip install pandas numpy scikit-learn xgboost lightgbm catboost jupyter`.
- Notebook workflow: `jupyter notebook model.ipynb` for analysis; for scripts expose CLIs like `python model.py --train` / `--evaluate` and keep paths/config in flags or env vars to allow offline runs.

## Coding Style & Naming Conventions
- PEP 8, 4-space indents, type hints, and short docstrings for public functions.
- Naming: `snake_case` for functions/vars, `PascalCase` for classes, `CONSTANT_CASE` for module-level constants.
- Keep preprocessing pure and side-effect free; isolate file I/O in thin wrappers. If adding formatters, default to `black` (88 cols) + `ruff`.

## Testing Guidelines
- Use pytest under `tests/` (`test_*.py`). Seed model training (`random_state=42`) so metrics stay reproducible.
- Fast checks: `pytest -q`. Mark expensive training runs with `@pytest.mark.slow` and run selectively before merging.
- Assert shapes and key metrics (e.g., feature count = 512 + metadata columns) to catch silent data drift.

## Data Handling & Reproducibility
- Never overwrite raw CSVs; copy before mutating. Version intermediate files and describe them briefly in `Doc/` or the PR body.
- Log parameters/metrics to JSON/YAML or CSV; keep plots/scripts under version control. Avoid committing huge binaries—compress or link to storage if unavoidable.

## Commit & Pull Request Guidelines
- Commit subjects: imperative, present tense (e.g., “Add LightGBM trainer”, “Refine feature scaling”). Split unrelated changes.
- PR checklist: context and summary, commands run (tests/training), datasets/artifacts touched, metrics/screenshots, linked issues.
- Call out breaking changes (schema, feature columns, CLI flags) and update notebooks/docs in the same PR.

## Branch KBS Work Plan
- Ingest & clean: strip BOM on `ldate`, cast freq cols to float, drop `0HZ`, set `leaktype` missing → `unknown`, leave freq NaN for tree models (store median imputer for others).
- Baseline features: raw freq (512 cols after drop) + `max_amp`, `mean_top3/5/10`, `band_220_280/740_780/3700_3800` (mean/max/std), ratios low/mid/high, `centroid/bandwidth/slope`, `days_from_start`, `month`, label-encoded `leaktype`.
- Validation: start with stratified K-Fold on `leaktype`; also try time-ordered split to check leakage. Track metrics (R²) and train time; log feature importance.
- Modeling order: LightGBM → XGBoost → CatBoost; optionally a `log1p(llevel)` variant. Compare imputed vs native-NaN handling.
- Deliverables: keep experiment logs in `Doc/` or notebook, generate `submission.csv` (id + llevel) from best model, note parameter set and preproc steps for reproducibility.
- Preprocess plans to compare:
  - P1: drop `0HZ`; freq NaN 그대로; `leaktype` → `unknown`; no impute.
  - P2: P1 + freq 중앙값 대체 + `num_freq_na` 행별 결측 카운트.
  - P3: P2 대신 `leaktype`별 중앙값 대체(없으면 전체 중앙값) + `num_freq_na`.
- Feature sets to compare:
  - F0: raw freq만.
  - F1: raw freq + 핵심 파생(`max_amp`, `max_freq`, `mean_top3/5/10`, band mean/max/std, 비율, `centroid/bandwidth/slope`, 날짜 파생, leaktype 인코딩).
  - F2: 파생만(요약형), raw 제외.
- Suggested combos (same CV for fairness): (P1,F0), (P1,F1), (P2,F1), (P2,F2). 기록: R², fit/predict 시간, top features.
- Validation strategy:
  - 목적: 과적합 방지 및 최근 구간 성능 확인. 최종 제출 전 반드시 라벨 있는 데이터에서 평가.
  - 미리 생성된 분할: `data/val_splits_grouped/<조합>/`에 시간 홀드아웃(`*_time.csv`)과 `leaktype` 층화 홀드아웃(`*_strat.csv`)이 준비됨 (조합: P1_F0, P1_F1, P2_F0, P2_F1, P2_F2, P3_F1).
  - 추가 검증이 필요할 때: Stratified K-Fold (`leaktype` 기준) 5–10 folds → `python KBS/model.py --task cv --models ... --preproc Px --features Fy --cv 5`.
  - 시간 홀드아웃 확인: `--task holdout --holdout-mode time --val-frac 0.2`.
  - 선택 조합 확정 후 전체 train 재학습 → 테스트 예측. 상호보완 모델 2–3개 블렌딩(`--task blend`)은 옵션.
- Date feature guidance:
  - Use `days_from_start`, `year`, `month` (optionally `year_month` category); skip `dayofweek` (정보량 낮음).
  - Train/test 날짜 분포는 동일 기간(2019-02~2021-02)로 유사하므로 시간 기반 누출은 낮으나, 시간 홀드아웃으로 한 번 확인.
- Date feature guidance:
  - Use `days_from_start`, `year`, `month` (optionally `year_month` category); skip `dayofweek` (정보량 낮음).
  - Train/test 날짜 분포는 동일 기간(2019-02~2021-02)로 유사하므로 시간 기반 누출은 낮으나, 시간 홀드아웃으로 한 번 확인.
