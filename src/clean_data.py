"""
Standard EDA cleaning steps: missing-value analysis, sentinel-value
handling, dropping unusably-sparse columns, and basic dtype sanity.
"""

import numpy as np
import pandas as pd


def missing_value_report(df):
    """Returns a DataFrame: column, missing_count, missing_pct — sorted worst first."""
    missing = df.isnull().sum()
    pct = (missing / len(df)) * 100
    report = pd.DataFrame({"missing_count": missing, "missing_pct": pct})
    report = report[report["missing_count"] > 0].sort_values("missing_pct", ascending=False)
    return report


def apply_sentinel_values(df, sentinel_map):
    """
    Replaces known error/placeholder values (e.g. DAYS_EMPLOYED == 365243,
    a documented anomaly meaning 'not currently employed') with NaN so they
    don't distort statistics and plots.
    """
    df = df.copy()
    for col, sentinel in (sentinel_map or {}).items():
        if col in df.columns:
            count = (df[col] == sentinel).sum()
            if count > 0:
                df.loc[df[col] == sentinel, col] = np.nan
                print(f"  Replaced {count:,} sentinel values ({sentinel}) in '{col}' with NaN")
    return df


def drop_sparse_columns(df, threshold=0.4):
    """Drops columns missing more than `threshold` fraction of values."""
    missing_frac = df.isnull().mean()
    to_drop = missing_frac[missing_frac > threshold].index.tolist()
    if to_drop:
        print(f"  Dropping {len(to_drop)} columns with >{threshold*100:.0f}% missing values:")
        print(f"    {to_drop[:10]}{' ...' if len(to_drop) > 10 else ''}")
    return df.drop(columns=to_drop), to_drop


def fix_days_columns(df):
    """
    This dataset (and many like it) store ages/employment length as
    negative day counts (e.g. DAYS_BIRTH = -12000 means ~33 years old).
    Adds human-readable positive-year versions alongside the originals.
    """
    df = df.copy()
    for col in df.columns:
        if col.startswith("DAYS_") and pd.api.types.is_numeric_dtype(df[col]):
            new_col = col.replace("DAYS_", "YEARS_")
            df[new_col] = (-df[col] / 365).round(1)
    return df


def clean_dataset(df, sentinel_map, missing_drop_threshold):
    print("Cleaning dataset...")
    df = apply_sentinel_values(df, sentinel_map)
    df, dropped_cols = drop_sparse_columns(df, threshold=missing_drop_threshold)
    df = fix_days_columns(df)

    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed > 0:
        print(f"  Removed {removed:,} duplicate rows")

    print(f"  Final shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df, dropped_cols
