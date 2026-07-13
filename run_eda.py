"""
Runs the full Credit EDA pipeline end-to-end: load -> clean -> univariate
-> bivariate -> report.

USAGE:
    python run_eda.py
    python run_eda.py --config configs/config.yaml
"""

import argparse
import os
import sys

import yaml

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.load_data import load_primary, load_secondary
from src.clean_data import clean_dataset, missing_value_report
from src.univariate import (
    plot_target_distribution, plot_numeric_distributions, plot_categorical_distributions
)
from src.bivariate import (
    plot_numeric_vs_target, plot_categorical_vs_target, plot_correlation_heatmap
)
from src.report import build_report


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Run the full Credit EDA pipeline")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg, clean_cfg, an_cfg, out_cfg = cfg["dataset"], cfg["cleaning"], cfg["analysis"], cfg["output"]

    figures_dir = out_cfg["figures_dir"]
    os.makedirs(figures_dir, exist_ok=True)
    dpi = out_cfg["figure_dpi"]
    target_col = ds_cfg["target_column"]

    print("=" * 60)
    print("STEP 1/5 — Loading data")
    print("=" * 60)
    df = load_primary(ds_cfg["raw_dir"], ds_cfg["primary_file"])
    _secondary_df = load_secondary(ds_cfg["raw_dir"], ds_cfg.get("secondary_file"))

    print("\n" + "=" * 60)
    print("STEP 2/5 — Cleaning data")
    print("=" * 60)
    missing_before = missing_value_report(df)
    print(f"  Columns with missing values before cleaning: {len(missing_before)}")
    df, dropped_cols = clean_dataset(
        df,
        sentinel_map=clean_cfg.get("sentinel_values"),
        missing_drop_threshold=clean_cfg["missing_drop_threshold"],
    )
    missing_after = missing_value_report(df)

    print("\n" + "=" * 60)
    print("STEP 3/5 — Univariate analysis")
    print("=" * 60)
    target_info = plot_target_distribution(df, target_col, figures_dir, dpi=dpi)
    numeric_results = plot_numeric_distributions(
        df, an_cfg["key_numeric_columns"], figures_dir, dpi=dpi
    )
    categorical_results = plot_categorical_distributions(
        df, an_cfg["key_categorical_columns"], figures_dir, dpi=dpi,
        max_categories=an_cfg["max_categories_to_plot"],
    )

    print("\n" + "=" * 60)
    print("STEP 4/5 — Bivariate analysis")
    print("=" * 60)
    numeric_vs_target = plot_numeric_vs_target(
        df, an_cfg["key_numeric_columns"], target_col, figures_dir, dpi=dpi
    )
    categorical_vs_target = plot_categorical_vs_target(
        df, an_cfg["key_categorical_columns"], target_col, figures_dir, dpi=dpi,
        max_categories=an_cfg["max_categories_to_plot"],
    )
    correlation_result = plot_correlation_heatmap(
        df, target_col, figures_dir, dpi=dpi, max_columns=an_cfg["max_correlation_columns"]
    )

    print("\n" + "=" * 60)
    print("STEP 5/5 — Building report")
    print("=" * 60)
    build_report(
        report_path=out_cfg["report_path"],
        df_shape=df.shape,
        dropped_cols=dropped_cols,
        missing_report=missing_after,
        target_info=target_info,
        numeric_results=numeric_results,
        categorical_results=categorical_results,
        numeric_vs_target_results=numeric_vs_target,
        categorical_vs_target_results=categorical_vs_target,
        correlation_result=correlation_result,
        target_col=target_col,
    )

    print("\nDone! Open outputs/report.md to see the full write-up with all charts.")


if __name__ == "__main__":
    main()
