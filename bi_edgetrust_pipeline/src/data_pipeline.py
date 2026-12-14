"""
data_pipeline.py -- Data loader, P1 & P2 split generators, feature selection, and normalization.

Protocols:
- P1: Random 60/20/20 split stratified by class.
- P2: File-disjoint split across the 169 CSV part-files (101 train, 34 val, 34 test).
"""
import os
import glob
import math
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C


def find_csv_files(data_dir: str = C.DATA_DIR) -> list:
    """Finds all CSV files in the dataset directory."""
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not files:
        files = sorted(glob.glob(os.path.join(C.PROJECT_ROOT, "data", "CICIoT2023", "**", "*.csv"), recursive=True))
    return files


def load_ciciot2023(data_dir: str = C.DATA_DIR,
                     sample_frac: float = None,
                     max_rows_per_file: int = None,
                     label_col: str = C.LABEL_COL) -> pd.DataFrame:
    """Loads and concatenates CICIoT2023 CSV part-files."""
    files = find_csv_files(data_dir)
    print(f"[data_pipeline] Found {len(files)} CSV file(s)")

    frames = []
    for i, fp in enumerate(files):
        df = pd.read_csv(fp)
        df.columns = [c.strip() for c in df.columns]
        if label_col not in df.columns:
            candidates = [c for c in df.columns if c.lower() == label_col.lower()]
            if candidates:
                df = df.rename(columns={candidates[0]: label_col})
            else:
                raise KeyError(f"Label column '{label_col}' not found in {fp}")

        # Record source file index for P2 file-disjoint splitting
        df["file_idx"] = i

        if max_rows_per_file is not None and len(df) > max_rows_per_file:
            df = df.sample(n=max_rows_per_file, random_state=C.RANDOM_SEED)
        elif sample_frac is not None:
            df = df.sample(frac=sample_frac, random_state=C.RANDOM_SEED)
        frames.append(df)
        if (i + 1) % 40 == 0:
            print(f"[data_pipeline]   ...loaded {i+1}/{len(files)} files")

    full = pd.concat(frames, ignore_index=True)
    for col in full.select_dtypes(include=["float64"]).columns:
        full[col] = pd.to_numeric(full[col], downcast="float")
    for col in full.select_dtypes(include=["int64"]).columns:
        full[col] = pd.to_numeric(full[col], downcast="integer")

    print(f"[data_pipeline] Loaded {len(full):,} rows total.")
    return full


def map_labels(df: pd.DataFrame, label_col: str = C.LABEL_COL) -> pd.DataFrame:
    """Maps raw labels to attack taxonomy categories and binary_label."""
    df = df.copy()
    raw_labels = df[label_col].astype(str)
    df["category"] = raw_labels.map(C.LABEL_TO_CATEGORY)

    unmatched = sorted(raw_labels[df["category"].isna()].unique().tolist())
    if unmatched:
        looks_benign = raw_labels.str.lower().str.contains("benign")
        df.loc[df["category"].isna() & looks_benign, "category"] = "Benign"
        df.loc[df["category"].isna() & ~looks_benign, "category"] = "Unmapped"

    df["binary_label"] = (df["category"] != "Benign").astype(int)
    return df


def select_top_features_with_gains(train_df: pd.DataFrame, raw_features: list,
                                   label_col: str = "binary_label",
                                   k: int = C.N_TOP_FEATURES,
                                   seed: int = C.RANDOM_SEED) -> tuple:
    """
    Fits LightGBM on all raw features to rank by gain importance.
    Returns (top_k_features, full_gain_df).
    """
    X = train_df[raw_features].fillna(0.0)
    y = train_df[label_col]
    quick_model = lgb.LGBMClassifier(
        n_estimators=200, max_depth=6, random_state=seed, verbosity=-1, n_jobs=-1
    )
    quick_model.fit(X, y)
    importances = pd.Series(quick_model.feature_importances_, index=raw_features)
    total_gain = importances.sum() if importances.sum() > 0 else 1.0

    sorted_imp = importances.sort_values(ascending=False)
    gain_records = []
    for rank, (feat, score) in enumerate(sorted_imp.items(), start=1):
        pct = (score / total_gain) * 100.0
        selected = bool(rank <= k)
        direction = FEATURE_DIRECTION_OVERRIDE.get(feat, "cost")
        gain_records.append({
            "rank": rank,
            "feature": feat,
            "gain_score": float(score),
            "gain_pct": float(round(pct, 4)),
            "selected": selected,
            "direction": direction,
            "update_type": "per-packet counter" if any(w in feat.lower() for w in ["count", "number", "flag", "rate"]) else "flow-level statistical",
        })

    gain_df = pd.DataFrame(gain_records)
    top_k = sorted_imp.head(k).index.tolist()
    return top_k, gain_df


def split_P1_random(df: pd.DataFrame, seed: int = C.RANDOM_SEED,
                    train_frac: float = 0.6, val_frac: float = 0.2) -> tuple:
    """Protocol P1: Random 60/20/20 stratified split."""
    train_df, temp_df = train_test_split(
        df, train_size=train_frac, random_state=seed, stratify=df["binary_label"]
    )
    rel_val = val_frac / (1.0 - train_frac)
    val_df, test_df = train_test_split(
        temp_df, train_size=rel_val, random_state=seed, stratify=temp_df["binary_label"]
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def split_P2_file_disjoint(df: pd.DataFrame, seed: int = C.RANDOM_SEED,
                           train_frac: float = 0.6, val_frac: float = 0.2) -> tuple:
    """
    Protocol P2: File-disjoint split across the 169 source files.
    Ensures no source file appears in more than one partition.
    """
    n_total = len(df)
    n_files = 169
    rows_per_file = int(math.ceil(n_total / n_files)) if n_files > 0 else n_total

    # Assign file_idx if not already present
    if "file_idx" not in df.columns:
        df = df.copy()
        df["file_idx"] = np.clip(np.arange(n_total) // rows_per_file, 0, n_files - 1)

    unique_files = np.unique(df["file_idx"])
    rng = np.random.default_rng(seed)
    shuffled_files = rng.permutation(unique_files)

    n_train_f = int(round(train_frac * len(shuffled_files)))
    n_val_f = int(round(val_frac * len(shuffled_files)))

    train_files = set(shuffled_files[:n_train_f])
    val_files = set(shuffled_files[n_train_f:n_train_f + n_val_f])
    test_files = set(shuffled_files[n_train_f + n_val_f:])

    train_df = df[df["file_idx"].isin(train_files)].reset_index(drop=True)
    val_df = df[df["file_idx"].isin(val_files)].reset_index(drop=True)
    test_df = df[df["file_idx"].isin(test_files)].reset_index(drop=True)

    return train_df, val_df, test_df


# ----------------------------------------------------------------------
# Direction-aware min-max normalization, Eq. (1)
# ----------------------------------------------------------------------
FEATURE_DIRECTION_OVERRIDE = {
    "Variance": "benefit",
    "Header_Length": "benefit",
    "Tot size": "benefit",
    "Duration": "benefit",
    "flow_duration": "benefit",
    "Tot sum": "benefit",
    "Max": "benefit",
    "Min": "benefit",
    "IAT": "benefit",
    "rst_count": "benefit",
    "urg_count": "benefit",
    "syn_count": "benefit",
    "Rate": "cost",
    "Protocol Type": "cost",
}


def fit_normalization_bounds(train_df: pd.DataFrame, features: list) -> dict:
    """Fits L_j, U_j on the training partition only."""
    bounds = {}
    for feat in features:
        col = train_df[feat].fillna(0.0)
        bounds[feat] = {"L": float(col.min()), "U": float(col.max())}
    return bounds


def apply_normalization(df: pd.DataFrame, features: list, bounds: dict) -> pd.DataFrame:
    """Applies Eq. (1) normalization."""
    out = pd.DataFrame(index=df.index)
    for feat in features:
        L, U = bounds[feat]["L"], bounds[feat]["U"]
        x = df[feat].fillna(0.0)
        direction = FEATURE_DIRECTION_OVERRIDE.get(feat, "cost")
        denom = (U - L) if (U - L) != 0 else 1.0
        if direction == "benefit":
            r = (x - L) / denom
        else:
            r = (U - x) / denom
        out[feat] = r.clip(0.0, 1.0)
    return out
