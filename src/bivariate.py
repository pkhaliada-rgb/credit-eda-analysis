"""
Bivariate analysis: examining how each factor relates to the target
(loan default), plus a correlation heatmap across numeric columns.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_style("whitegrid")
PALETTE = ["#032B9F", "#F8AB01"]


def plot_numeric_vs_target(df, columns, target_col, figures_dir, dpi=150):
    saved = []
    if target_col not in df.columns:
        print(f"  Skipping numeric-vs-target — target '{target_col}' not found.")
        return saved

    for col in columns:
        if col not in df.columns:
            continue
        plot_df = df[[col, target_col]].dropna()
        if plot_df.empty:
            continue

        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.boxplot(data=plot_df, x=target_col, y=col, hue=target_col,
                    palette=PALETTE, legend=False, ax=ax)
        ax.set_title(f"{col} by {target_col}", fontsize=12, fontweight="bold")
        fig.tight_layout()

        fname = f"bivariate_{col}_vs_target.png"
        path = os.path.join(figures_dir, fname)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)

        means_by_target = plot_df.groupby(target_col)[col].mean().to_dict()
        saved.append({"column": col, "path": path, "means_by_target": means_by_target})
        print(f"  Saved: {path}")
    return saved


def plot_categorical_vs_target(df, columns, target_col, figures_dir, dpi=150, max_categories=12):
    saved = []
    if target_col not in df.columns:
        print(f"  Skipping categorical-vs-target — target '{target_col}' not found.")
        return saved

    for col in columns:
        if col not in df.columns:
            continue
        top_cats = df[col].value_counts().head(max_categories).index
        plot_df = df[df[col].isin(top_cats)][[col, target_col]].dropna()
        if plot_df.empty:
            continue

        default_rate = (plot_df.groupby(col)[target_col].mean() * 100).sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.barplot(x=default_rate.values, y=default_rate.index.astype(str), color=PALETTE[1], ax=ax)
        ax.set_title(f"Default Rate (%) by {col}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Default rate (%)")
        fig.tight_layout()

        fname = f"bivariate_{col}_default_rate.png"
        path = os.path.join(figures_dir, fname)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)

        saved.append({"column": col, "path": path,
                       "highest_risk_category": default_rate.index[0],
                       "highest_risk_pct": round(float(default_rate.iloc[0]), 2)})
        print(f"  Saved: {path}")
    return saved


def plot_correlation_heatmap(df, target_col, figures_dir, dpi=150, max_columns=20):
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        print("  Skipping correlation heatmap — not enough numeric columns.")
        return None

    if target_col in numeric_df.columns and numeric_df.shape[1] > max_columns:
        top_corr_cols = numeric_df.corr()[target_col].abs().sort_values(ascending=False).head(max_columns).index
        numeric_df = numeric_df[top_corr_cols]
    else:
        numeric_df = numeric_df.iloc[:, :max_columns]

    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax,
                cbar_kws={"label": "Correlation"})
    ax.set_title("Correlation Heatmap (top numeric features)", fontsize=13, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(figures_dir, "correlation_heatmap.png")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  Saved: {path}")

    top_pairs = []
    if target_col in corr.columns:
        target_corr = corr[target_col].drop(target_col).abs().sort_values(ascending=False).head(5)
        top_pairs = list(target_corr.items())

    return {"path": path, "top_correlated_with_target": top_pairs}
