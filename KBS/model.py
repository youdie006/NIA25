"""
Preprocessing + feature pipeline + model zoo for Track1 (KBS branch).

Supports:
- 전처리 플랜: P1(NaN 유지), P2(중앙값+num_freq_na), P3(leaktype별 중앙값+num_freq_na)
- 피처셋: F0(raw), F1(raw+파생), F2(파생만)
- 검증: Stratified K-Fold / 시간 기반 홀드아웃
- 모델: KNN, Decision Tree, RandomForest, ExtraTrees, GradientBoosting, LightGBM, XGBoost, CatBoost
- CLI: dump(피처 저장), cv, holdout, train, blend
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)

DATA_DIR = Path("Data")
TRAIN_PATH = DATA_DIR / "track1_train.csv"
TEST_PATH = DATA_DIR / "track1_test.csv"

# Band definitions (Hz)
BANDS = {
    "band_220_280": (220, 280),
    "band_740_780": (740, 780),
    "band_3700_3800": (3700, 3800),
    "band_low": (0, 500),
    "band_mid": (510, 1500),
    "band_high": (1510, 5120),
}

TOPK_LIST = (1, 3, 5, 10)
EPS = 1e-9


# ---------- 기본 유틸 ----------
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=lambda c: c.replace("\ufeff", "").strip())


def get_freq_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.upper().endswith("HZ") and c[:-2].isdigit()]


def parse_freq_hz(freq_cols: List[str]) -> np.ndarray:
    return np.array([int(c.upper().replace("HZ", "")) for c in freq_cols], dtype=np.int32)


def drop_zero_band(df: pd.DataFrame, freq_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    if "0HZ" in freq_cols:
        freq_cols = [c for c in freq_cols if c != "0HZ"]
        df = df.drop(columns=["0HZ"], errors="ignore")
    return df, freq_cols


def add_date_features(df: pd.DataFrame, date_min: pd.Timestamp) -> pd.DataFrame:
    dt = pd.to_datetime(df["ldate"].astype(str), errors="coerce")
    df["days_from_start"] = (dt - date_min).dt.days
    df["month"] = dt.dt.month
    return df


def encode_leaktype(series: pd.Series, mapping: Dict[str, int]) -> pd.Series:
    return series.map(mapping).fillna(-1).astype(int)


def build_strat_labels(leaktype_enc: pd.Series, y: Optional[pd.Series], mode: str = "leaktype", bins: int = 5):
    if mode == "leaktype" or y is None:
        return leaktype_enc
    # hybrid: leaktype + llevel bin
    binned = pd.qcut(y, q=bins, labels=False, duplicates="drop")
    return leaktype_enc * (bins + 1) + binned


# ---------- 전처리 설정 ----------
@dataclass
class PreprocessConfig:
    impute: str = "none"  # none | median | median_by_leaktype
    add_na_count: bool = False
    fill_leaktype: bool = True
    drop_zero: bool = True


PREPROC_PLANS: Dict[str, PreprocessConfig] = {
    "P1": PreprocessConfig(impute="none", add_na_count=False, drop_zero=True),
    "P2": PreprocessConfig(impute="median", add_na_count=True, drop_zero=True),
    "P3": PreprocessConfig(impute="median_by_leaktype", add_na_count=True, drop_zero=True),
}

FEATURE_SETS = {
    "F0": "raw_only",
    "F1": "raw_plus_derived",
    "F2": "derived_only",
}


# ---------- 전처리 fit / transform ----------
def fit_preprocess(train_df: pd.DataFrame, cfg: PreprocessConfig):
    df = clean_columns(train_df.copy())
    freq_cols = get_freq_cols(df)
    if cfg.drop_zero:
        df, freq_cols = drop_zero_band(df, freq_cols)
    freq_hz = parse_freq_hz(freq_cols)

    if cfg.fill_leaktype:
        df["leaktype"] = df["leaktype"].fillna("unknown")

    leaktype_mapping = {lt: i for i, lt in enumerate(sorted(df["leaktype"].unique()))}
    date_min = pd.to_datetime(df["ldate"].astype(str), errors="coerce").min()

    freq_median_global = None
    freq_median_by_lt = None
    if cfg.impute == "median":
        freq_median_global = df[freq_cols].median()
    elif cfg.impute == "median_by_leaktype":
        freq_median_by_lt = df.groupby("leaktype")[freq_cols].median()
        freq_median_global = df[freq_cols].median()

    artifacts = {
        "freq_cols": freq_cols,
        "freq_hz": freq_hz,
        "leaktype_mapping": leaktype_mapping,
        "date_min": date_min,
        "freq_median_global": freq_median_global,
        "freq_median_by_lt": freq_median_by_lt,
    }

    df = apply_preprocess(df, artifacts, cfg)
    return df, artifacts


def apply_preprocess(df: pd.DataFrame, artifacts: Dict, cfg: PreprocessConfig) -> pd.DataFrame:
    df = clean_columns(df.copy())
    freq_cols = artifacts["freq_cols"]
    if cfg.drop_zero:
        df = df.drop(columns=["0HZ"], errors="ignore")

    if cfg.fill_leaktype and "leaktype" in df.columns:
        df["leaktype"] = df["leaktype"].fillna("unknown")

    if cfg.add_na_count:
        df["num_freq_na"] = df[freq_cols].isna().sum(axis=1)

    if cfg.impute == "median":
        df[freq_cols] = df[freq_cols].fillna(artifacts["freq_median_global"])
    elif cfg.impute == "median_by_leaktype" and "leaktype" in df.columns:
        med_by_lt = artifacts["freq_median_by_lt"]
        med_global = artifacts["freq_median_global"]

        def fill_row(row):
            lt = row.get("leaktype", None)
            if lt in med_by_lt.index:
                return row[freq_cols].fillna(med_by_lt.loc[lt]).fillna(med_global)
            return row[freq_cols].fillna(med_global)

        freq_filled = []
        for _, r in df.iterrows():
            freq_filled.append(fill_row(r))
        df[freq_cols] = pd.DataFrame(freq_filled, index=df.index)
    return df


# ---------- 피처 엔지니어링 ----------
def band_mask(freq_hz: np.ndarray, low: int, high: int) -> np.ndarray:
    return (freq_hz >= low) & (freq_hz <= high)


def compute_band_stats(freq_vals: np.ndarray, freq_hz: np.ndarray, bands: Dict[str, Tuple[int, int]]):
    stats = {"band_mean": {}, "band_max": {}, "band_std": {}}
    for name, (low, high) in bands.items():
        mask = band_mask(freq_hz, low, high)
        if not mask.any():
            for k in stats:
                stats[k][name] = np.nan
            continue
        band_vals = freq_vals[:, mask]
        stats["band_mean"][name] = np.nanmean(band_vals, axis=1)
        stats["band_max"][name] = np.nanmax(band_vals, axis=1)
        stats["band_std"][name] = np.nanstd(band_vals, axis=1)
    return stats


def compute_topk_features(freq_vals: np.ndarray, freq_hz: np.ndarray, k_list=TOPK_LIST):
    n, _ = freq_vals.shape
    valid_counts = np.isfinite(freq_vals).sum(axis=1)
    filled = np.where(np.isfinite(freq_vals), freq_vals, -np.inf)

    result = {
        "max_amp": np.nanmax(freq_vals, axis=1),
        "max_freq": np.full(n, np.nan),
    }
    max_idx = np.nanargmax(freq_vals, axis=1)
    result["max_freq"] = freq_hz[max_idx]

    for k in k_list:
        topk = np.partition(filled, -k, axis=1)[:, -k:]
        cond = valid_counts >= k
        topk_mean = np.where(cond, np.nanmean(topk, axis=1), np.nan)
        result[f"mean_top{k}"] = topk_mean

    result["amp_ratio_top1_to_top10"] = result["max_amp"] / (result.get("mean_top10") + EPS)
    return result


def compute_shape_features(freq_vals: np.ndarray, freq_hz: np.ndarray):
    weights = np.where(np.isfinite(freq_vals), freq_vals, 0.0)
    sum_w = weights.sum(axis=1)
    centroid = (weights * freq_hz).sum(axis=1) / (sum_w + EPS)

    diff = freq_hz - centroid[:, None]
    bandwidth = np.sqrt((weights * diff**2).sum(axis=1) / (sum_w + EPS))

    slopes = []
    x = freq_hz
    x_center = x - x.mean()
    x_var = (x_center**2).sum()
    log_vals = np.log1p(np.where(np.isfinite(freq_vals), freq_vals, 0.0))
    for row in log_vals:
        y_center = row - row.mean()
        slope = (x_center * y_center).sum() / (x_var + EPS)
        slopes.append(slope)

    return {
        "centroid": centroid,
        "bandwidth": bandwidth,
        "slope": np.array(slopes),
    }


def build_features(df: pd.DataFrame, artifacts: Dict, feature_set: str, is_train: bool = True):
    freq_cols = artifacts["freq_cols"]
    freq_hz = artifacts["freq_hz"]
    leaktype_map = artifacts["leaktype_mapping"]
    date_min = artifacts["date_min"]

    y = df["llevel"].copy() if is_train and "llevel" in df.columns else None
    base = df.copy()
    base = add_date_features(base, date_min)
    base["leaktype_enc"] = encode_leaktype(base["leaktype"], leaktype_map) if "leaktype" in base else -1

    freq_vals = base[freq_cols].to_numpy(dtype=float)
    freq_features = pd.DataFrame(index=base.index)

    topk = compute_topk_features(freq_vals, freq_hz)
    for k, v in topk.items():
        freq_features[k] = v

    band_stats = compute_band_stats(freq_vals, freq_hz, BANDS)
    for stat_name, bands in band_stats.items():
        for bname, arr in bands.items():
            freq_features[f"{stat_name}_{bname}"] = arr

    freq_features["ratio_low_high"] = freq_features["band_mean_band_220_280"] / (
        freq_features["band_mean_band_3700_3800"] + EPS
    )
    freq_features["ratio_low_mid"] = freq_features["band_mean_band_220_280"] / (
        freq_features["band_mean_band_740_780"] + EPS
    )

    shape_feats = compute_shape_features(freq_vals, freq_hz)
    for k, v in shape_feats.items():
        freq_features[k] = v

    if FEATURE_SETS[feature_set] == "raw_only":
        X = base[freq_cols].copy()
    elif FEATURE_SETS[feature_set] == "raw_plus_derived":
        X = pd.concat(
            [
                base[freq_cols],
                freq_features,
                base[["days_from_start", "month", "leaktype_enc"]],
            ],
            axis=1,
        )
        if "num_freq_na" in base.columns:
            X["num_freq_na"] = base["num_freq_na"]
    elif FEATURE_SETS[feature_set] == "derived_only":
        cols = ["days_from_start", "month", "leaktype_enc"]
        if "num_freq_na" in base.columns:
            cols.append("num_freq_na")
        X = pd.concat([freq_features, base[cols]], axis=1)
    else:
        raise ValueError(f"Unknown feature set: {feature_set}")

    return X, y


# ---------- 데이터 로드 & 데이터셋 생성 ----------
def load_train_test(train_path: Path = TRAIN_PATH, test_path: Path = TEST_PATH):
    train = pd.read_csv(train_path, encoding="utf-8-sig")
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    return train, test


def make_datasets(
    preproc_plan: str = "P1",
    feature_set: str = "F1",
    sample_frac: Optional[float] = None,
    random_state: int = 42,
    return_strat_labels: bool = False,
    return_dates: bool = False,
    target_log1p: bool = False,
):
    cfg = PREPROC_PLANS[preproc_plan]
    train, test = load_train_test()
    if sample_frac:
        train = train.sample(frac=sample_frac, random_state=random_state)

    train_proc, artifacts = fit_preprocess(train, cfg)
    test_proc = apply_preprocess(test, artifacts, cfg)

    X_train, y_train = build_features(train_proc, artifacts, feature_set, is_train=True)
    X_test, _ = build_features(test_proc, artifacts, feature_set, is_train=False)

    if target_log1p and y_train is not None:
        y_train = np.log1p(y_train)

    strat_labels = None
    if return_strat_labels and "leaktype" in train_proc.columns:
        strat_labels = encode_leaktype(train_proc["leaktype"], artifacts["leaktype_mapping"])

    ldate_series = train_proc["ldate"] if return_dates else None
    meta = {
        "artifacts": artifacts,
        "preproc_plan": preproc_plan,
        "feature_set": feature_set,
    }
    return (X_train, y_train, strat_labels, ldate_series), (X_test, test.get("id")), meta


# ---------- 모델 ----------
def build_model(name: str, random_state: int = 42):
    n = name.lower()
    if n in {"knn"}:
        return KNeighborsRegressor(n_neighbors=5, weights="distance", p=2)
    if n in {"dt", "decision_tree"}:
        return DecisionTreeRegressor(random_state=random_state, max_depth=None)
    if n in {"rf", "random_forest"}:
        return RandomForestRegressor(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            max_depth=None,
        )
    if n in {"et", "extra_trees"}:
        return ExtraTreesRegressor(
            n_estimators=400,
            random_state=random_state,
            n_jobs=-1,
            max_depth=None,
        )
    if n in {"gbr", "gboost", "gbdt"}:
        return GradientBoostingRegressor(random_state=random_state)
    if n in {"lgbm", "lightgbm"}:
        try:
            from lightgbm import LGBMRegressor
        except ImportError as e:
            raise ImportError("lightgbm is not installed; pip install lightgbm") from e
        return LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
        )
    if n in {"xgb", "xgboost"}:
        try:
            from xgboost import XGBRegressor
        except ImportError as e:
            raise ImportError("xgboost is not installed; pip install xgboost") from e
        return XGBRegressor(
            n_estimators=890,
            learning_rate=0.05243,
            max_depth=8,
            min_child_weight=4.0917,
            subsample=0.8700,
            colsample_bytree=0.6518,
            gamma=0.21097,
            reg_lambda=0.50715,
            reg_alpha=0.10557,
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=-1,
        )
    if n in {"cat", "catboost", "cbr"}:
        try:
            from catboost import CatBoostRegressor
        except ImportError as e:
            raise ImportError("catboost is not installed; pip install catboost") from e
        return CatBoostRegressor(
            iterations=700,
            learning_rate=0.05,
            depth=8,
            loss_function="RMSE",
            random_state=random_state,
            verbose=0,
        )
    raise ValueError(f"Unknown model: {name}")


# ---------- 스플릿/검증 ----------
def make_time_holdout_indices(ldate_series: pd.Series, val_frac: float = 0.2):
    # use positional indices to stay compatible with iloc
    order = np.argsort(ldate_series.to_numpy())
    split_idx = int(len(order) * (1 - val_frac))
    train_idx = order[:split_idx]
    val_idx = order[split_idx:]
    return train_idx, val_idx


def make_splitter(mode: str, strat_labels: Optional[pd.Series], cv: int, random_state: int):
    if mode == "strat":
        return StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    if mode == "kfold":
        return KFold(n_splits=cv, shuffle=True, random_state=random_state)
    raise ValueError(f"Unknown split mode: {mode}")


def cv_evaluate(
    model_names: Iterable[str],
    preproc_plan: str = "P1",
    feature_set: str = "F1",
    cv: int = 5,
    split_mode: str = "strat",
    stratify_mode: str = "leaktype",
    sample_frac: Optional[float] = None,
    random_state: int = 42,
    log_path: Optional[Path] = None,
    verbose: bool = True,
    target_log1p: bool = False,
):
    (X_train, y_train, strat_labels, _), _, _ = make_datasets(
        preproc_plan=preproc_plan,
        feature_set=feature_set,
        sample_frac=sample_frac,
        random_state=random_state,
        return_strat_labels=True,
        return_dates=False,
        target_log1p=target_log1p,
    )
    strat_used = strat_labels
    if split_mode == "strat":
        strat_used = build_strat_labels(strat_labels, y_train, mode=stratify_mode)
    splitter = make_splitter(split_mode, strat_used if split_mode == "strat" else None, cv=cv, random_state=random_state)
    results = {}
    for name in model_names:
        r2_scores = []
        rmse_scores = []
        for tr_idx, va_idx in splitter.split(X_train, strat_used if split_mode == "strat" else y_train):
            model = build_model(name, random_state=random_state)
            model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            pred = model.predict(X_train.iloc[va_idx])
            y_true = y_train.iloc[va_idx]
            if target_log1p:
                pred = np.expm1(pred)
                y_true = np.expm1(y_true)
            r2_scores.append(r2_score(y_true, pred))
            # squared=False is only in newer sklearn; fallback for compatibility
            try:
                rmse = mean_squared_error(y_true, pred, squared=False)
            except TypeError:
                rmse = mean_squared_error(y_true, pred) ** 0.5
            rmse_scores.append(rmse)
        results[name] = {
            "mean_r2": float(np.mean(r2_scores)),
            "std_r2": float(np.std(r2_scores)),
            "mean_rmse": float(np.mean(rmse_scores)),
            "std_rmse": float(np.std(rmse_scores)),
            "folds_r2": r2_scores,
            "folds_rmse": rmse_scores,
        }
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        import json

        with open(log_path, "w") as f:
            json.dump(
                {
                    "task": "cv",
                    "models": list(model_names),
                    "preproc": preproc_plan,
                    "features": feature_set,
                    "cv": cv,
                    "split_mode": split_mode,
                    "stratify_mode": stratify_mode,
                    "sample_frac": sample_frac,
                    "target_log1p": target_log1p,
                    "results": results,
                },
                f,
                indent=2,
            )
    if verbose:
        for name, res in results.items():
            print(
                f"[cv] {name}: mean R2={res['mean_r2']:.4f} (std={res['std_r2']:.4f}) "
                f"mean RMSE={res['mean_rmse']:.4f} (std={res['std_rmse']:.4f}) "
                f"folds R2={res['folds_r2']} RMSE={res['folds_rmse']}"
            )
    return results


def holdout_evaluate(
    model_names: Iterable[str],
    preproc_plan: str = "P1",
    feature_set: str = "F1",
    val_frac: float = 0.2,
    split_mode: str = "time",
    stratify_mode: str = "leaktype",
    sample_frac: Optional[float] = None,
    random_state: int = 42,
    log_path: Optional[Path] = None,
    target_log1p: bool = False,
):
    (X_train, y_train, strat_labels, ldate_series), _, _ = make_datasets(
        preproc_plan=preproc_plan,
        feature_set=feature_set,
        sample_frac=sample_frac,
        random_state=random_state,
        return_strat_labels=True,
        return_dates=True,
        target_log1p=target_log1p,
    )
    results = {}
    if split_mode == "time":
        tr_idx, va_idx = make_time_holdout_indices(ldate_series, val_frac=val_frac)
    elif split_mode == "strat":
        strat_used = build_strat_labels(strat_labels, y_train, mode=stratify_mode)
        tr_idx, va_idx = train_test_split(
            np.arange(len(X_train)),
            test_size=val_frac,
            random_state=random_state,
            stratify=strat_used,
        )
    else:
        raise ValueError(f"Unknown holdout split_mode: {split_mode}")

    for name in model_names:
        model = build_model(name, random_state=random_state)
        model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        pred = model.predict(X_train.iloc[va_idx])
        y_true = y_train.iloc[va_idx]
        if target_log1p:
            pred = np.expm1(pred)
            y_true = np.expm1(y_true)
        try:
            rmse = mean_squared_error(y_true, pred, squared=False)
        except TypeError:
            rmse = mean_squared_error(y_true, pred) ** 0.5
        r2 = r2_score(y_true, pred)
        results[name] = {"r2": float(r2), "rmse": float(rmse)}
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        import json

        with open(log_path, "w") as f:
            json.dump(
                {
                    "task": "holdout",
                    "models": list(model_names),
                    "preproc": preproc_plan,
                    "features": feature_set,
                    "val_frac": val_frac,
                    "split_mode": split_mode,
                    "stratify_mode": stratify_mode,
                    "sample_frac": sample_frac,
                    "target_log1p": target_log1p,
                    "results": results,
                },
                f,
                indent=2,
            )
    return results


# ---------- 학습/블렌딩 ----------
def train_and_predict(
    model_name: str,
    preproc_plan: str = "P1",
    feature_set: str = "F1",
    sample_frac: Optional[float] = None,
    random_state: int = 42,
    val_frac: Optional[float] = None,
    eval_verbose: Optional[int] = None,
    eval_log_path: Optional[Path] = None,
    target_log1p: bool = False,
):
    (X_train, y_train, strat_labels, _), (X_test, test_id), _ = make_datasets(
        preproc_plan=preproc_plan,
        feature_set=feature_set,
        sample_frac=sample_frac,
        random_state=random_state,
        return_strat_labels=True,
        return_dates=False,
        target_log1p=target_log1p,
    )
    model_name_lower = model_name.lower()

    # 내부 validation + early stopping (부스팅 모델에 한함)
    if val_frac and model_name_lower in {"lgbm", "lightgbm", "xgb", "xgboost", "cat", "catboost", "cbr"}:
        tr_idx, va_idx = train_test_split(
            np.arange(len(X_train)),
            test_size=val_frac,
            random_state=random_state,
            stratify=strat_labels if strat_labels is not None else None,
        )
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]

        if model_name_lower in {"lgbm", "lightgbm"}:
            try:
                from lightgbm import LGBMRegressor
            except ImportError as e:
                raise ImportError("lightgbm is not installed; pip install lightgbm") from e
            model = build_model(model_name, random_state=random_state)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric="rmse",
                early_stopping_rounds=50,
                verbose=eval_verbose if eval_verbose is not None else False,
            )
            if eval_log_path:
                eval_log_path.parent.mkdir(parents=True, exist_ok=True)
                import json
                json.dump(model.evals_result_, open(eval_log_path, "w"), indent=2)
            preds = model.predict(X_test, num_iteration=model.best_iteration_)
            if target_log1p:
                preds = np.expm1(preds)
            return preds, test_id

        if model_name_lower in {"xgb", "xgboost"}:
            try:
                from xgboost import XGBRegressor  # noqa: F401
            except ImportError as e:
                raise ImportError("xgboost is not installed; pip install xgboost") from e
            model = build_model(model_name, random_state=random_state)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                verbose=eval_verbose if eval_verbose is not None else False,
                early_stopping_rounds=50,
            )
            if eval_log_path:
                eval_log_path.parent.mkdir(parents=True, exist_ok=True)
                import json
                json.dump(model.evals_result(), open(eval_log_path, "w"), indent=2)
            preds = model.predict(X_test, iteration_range=(0, model.best_iteration + 1 if hasattr(model, "best_iteration") else None))
            if target_log1p:
                preds = np.expm1(preds)
            return preds, test_id

        if model_name_lower in {"cat", "catboost", "cbr"}:
            try:
                from catboost import CatBoostRegressor  # noqa: F401
            except ImportError as e:
                raise ImportError("catboost is not installed; pip install catboost") from e
            model = build_model(model_name, random_state=random_state)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                use_best_model=True,
                verbose=eval_verbose if eval_verbose is not None else False,
            )
            if eval_log_path:
                eval_log_path.parent.mkdir(parents=True, exist_ok=True)
                import json
                json.dump(model.get_evals_result(), open(eval_log_path, "w"), indent=2)
            preds = model.predict(X_test)
            if target_log1p:
                preds = np.expm1(preds)
            return preds, test_id

    # 기본: 전체 train 사용
    model = build_model(model_name, random_state=random_state)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    if target_log1p:
        preds = np.expm1(preds)
    return preds, test_id


def blend_predict(
    model_names: Iterable[str],
    weights: Optional[List[float]] = None,
    preproc_plan: str = "P1",
    feature_set: str = "F1",
    sample_frac: Optional[float] = None,
    random_state: int = 42,
):
    (X_train, y_train, _, _), (X_test, test_id), _ = make_datasets(
        preproc_plan=preproc_plan,
        feature_set=feature_set,
        sample_frac=sample_frac,
        random_state=random_state,
        return_strat_labels=False,
        return_dates=False,
    )
    preds_list = []
    for i, name in enumerate(model_names):
        model = build_model(name, random_state=random_state + i)
        model.fit(X_train, y_train)
        preds_list.append(model.predict(X_test))
    preds_stack = np.vstack(preds_list)
    if weights is None:
        weights = np.ones(len(preds_list)) / len(preds_list)
    weights = np.array(weights, dtype=float)
    weights = weights / weights.sum()
    blended = np.average(preds_stack, axis=0, weights=weights)
    return blended, test_id


# ---------- CLI ----------
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build datasets and run models (CV/holdout/train/blend).")
    parser.add_argument("--task", choices=["dump", "cv", "holdout", "train", "blend"], default="dump")
    parser.add_argument("--models", default="lgbm", help="Comma-separated model names.")
    parser.add_argument("--preproc", default="P1", choices=list(PREPROC_PLANS.keys()))
    parser.add_argument("--features", default="F1", choices=list(FEATURE_SETS.keys()))
    parser.add_argument("--cv", type=int, default=5, help="CV folds for task=cv")
    parser.add_argument("--holdout-mode", choices=["time", "strat"], default="time")
    parser.add_argument("--val-frac", type=float, default=0.2, help="Validation fraction for holdout")
    parser.add_argument("--stratify-mode", choices=["leaktype", "hybrid"], default="leaktype", help="Stratify labels: leaktype only or leaktype + llevel bin")
    parser.add_argument("--sample-frac", type=float, default=None, help="Optional fraction of train for quick runs.")
    parser.add_argument("--out-train", default="X_train.npy")
    parser.add_argument("--out-target", default="y_train.npy")
    parser.add_argument("--out-test", default="X_test.npy")
    parser.add_argument("--out-sub", default="submission.csv")
    parser.add_argument("--weights", default=None, help="Comma-separated weights for blend.")
    parser.add_argument("--train-val-frac", type=float, default=None, help="Internal val fraction for train task (boosting models)")
    parser.add_argument("--log-path", default=None, help="Optional path to save JSON results for cv/holdout")
    parser.add_argument("--eval-verbose", type=int, default=None, help="Verbose interval for boosting eval (train task)")
    parser.add_argument("--eval-log-path", default=None, help="Path to save evals_result (train task)")
    parser.add_argument("--target-log1p", action="store_true", help="Apply log1p to target during training/CV/holdout")
    args = parser.parse_args()

    model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.task == "dump":
        (X_train, y_train, _, _), (X_test, test_id), meta = make_datasets(
            preproc_plan=args.preproc,
            feature_set=args.features,
            sample_frac=args.sample_frac,
            return_strat_labels=False,
            return_dates=False,
            target_log1p=args.target_log1p,
        )
        np.save(args.out_train, X_train.to_numpy())
        if y_train is not None:
            np.save(args.out_target, y_train.to_numpy())
        np.save(args.out_test, X_test.to_numpy())
        if test_id is not None:
            pd.Series(test_id).to_csv("test_id.csv", index=False)
        print(f"[dump] Saved train to {args.out_train}, target to {args.out_target}, test to {args.out_test}")
        print(f"Shapes: X_train {X_train.shape}, X_test {X_test.shape}")
        print(f"Meta: {meta['preproc_plan']} / {meta['feature_set']}")
        return

if args.task == "cv":
        results = cv_evaluate(
            model_names=model_list,
            preproc_plan=args.preproc,
            feature_set=args.features,
            cv=args.cv,
            split_mode="strat",
            stratify_mode=args.stratify_mode,
            sample_frac=args.sample_frac,
            log_path=Path(args.log_path) if args.log_path else None,
            target_log1p=args.target_log1p,
        )
        for name, res in results.items():
            print(
                f"[cv] {name}: mean R2={res['mean_r2']:.4f} (std={res['std_r2']:.4f}) "
                f"mean RMSE={res['mean_rmse']:.4f} (std={res['std_rmse']:.4f}) "
                f"folds R2={res['folds_r2']} RMSE={res['folds_rmse']}"
            )
        return

    if args.task == "holdout":
        results = holdout_evaluate(
            model_names=model_list,
            preproc_plan=args.preproc,
            feature_set=args.features,
            val_frac=args.val_frac,
            split_mode=args.holdout_mode,
            stratify_mode=args.stratify_mode,
            sample_frac=args.sample_frac,
            log_path=Path(args.log_path) if args.log_path else None,
            target_log1p=args.target_log1p,
        )
        for name, res in results.items():
            rmse_part = f" RMSE={res['rmse']:.4f}" if 'rmse' in res else ""
            print(f"[holdout-{args.holdout_mode}] {name}: R2={res['r2']:.4f}{rmse_part}")
        return

    if args.task == "train":
        preds, test_id = train_and_predict(
            model_name=model_list[0],
            preproc_plan=args.preproc,
            feature_set=args.features,
            sample_frac=args.sample_frac,
            val_frac=args.train_val_frac,
            eval_verbose=args.eval_verbose,
            eval_log_path=Path(args.eval_log_path) if args.eval_log_path else None,
            target_log1p=args.target_log1p,
        )
        sub = pd.DataFrame({"id": test_id, "llevel": preds})
        sub.to_csv(args.out_sub, index=False)
        print(f"[train] Saved submission to {args.out_sub} using model {model_list[0]}")
        return

    if args.task == "blend":
        weights = None
        if args.weights:
            weights = [float(w) for w in args.weights.split(",")]
        preds, test_id = blend_predict(
            model_names=model_list,
            weights=weights,
            preproc_plan=args.preproc,
            feature_set=args.features,
            sample_frac=args.sample_frac,
        )
        sub = pd.DataFrame({"id": test_id, "llevel": preds})
        sub.to_csv(args.out_sub, index=False)
        print(f"[blend] Saved submission to {args.out_sub} using models {model_list}")
        return

    raise ValueError(f"Unknown task: {args.task}")


if __name__ == "__main__":
    main()
