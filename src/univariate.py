"""
Univariate analysis: examining one column at a time.
Produces distribution plots for the target, key numeric columns, and key
categorical columns.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
PALETTE = ["#032B9F", "#F8AB01"]


def plot_target_distribution(df, target_col, figures_dir, dpi=150):
    if target_col not in df.columns:
        print(f"  Skipping target distribution — '{target_col}' not found.")
        return None

    counts = df[target_col].value_counts().sort_index()
    pct = (counts / counts.sum() * 100).round(1)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(counts.index.astype(str), counts.values, color=PALETTE[:len(counts)])
    for bar, p in zip(bars, pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{p}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title(f"Target Distribution: {target_col}", fontsize=13, fontweight="bold")
    ax.set_xlabel(target_col)
    ax.set_ylabel("Number of applicants")
    fig.tight_layout()

    path = os.path.join(figures_dir, "target_distribution.png")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  Saved: {path}")
    return {"path": path, "counts": counts.to_dict(), "pct": pct.to_dict()}


def plot_numeric_distributions(df, columns, figures_dir, dpi=150):
    saved = []
    for col in columns:
        if col not in df.columns:
            print(f"  Skipping '{col}' — not found in dataset.")
            continue
        series = df[col].dropna()
        if series.empty:
            continue

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(series, kde=True, color=PALETTE[0], ax=ax)
        ax.set_title(f"Distribution: {col}", fontsize=12, fontweight="bold")
        ax.set_xlabel(col)
        fig.tight_layout()

        fname = f"univariate_{col}.png"
        path = os.path.join(figures_dir, fname)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append({"column": col, "path": path,
                       "mean": series.mean(), "median": series.median(),
                       "std": series.std()})
        print(f"  Saved: {path}")
    return saved


def plot_categorical_distributions(df, columns, figures_dir, dpi=150, max_categories=12):
    saved = []
    for col in columns:
        if col not in df.columns:
            print(f"  Skipping '{col}' — not found in dataset.")
            continue
        counts = df[col].value_counts().head(max_categories)
        if counts.empty:
            continue

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(x=counts.values, y=counts.index.astype(str), color=PALETTE[0], ax=ax)
        ax.set_title(f"Distribution: {col}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Count")
        fig.tight_layout()

        fname = f"univariate_{col}.png"
        path = os.path.join(figures_dir, fname)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        saved.append({"column": col, "path": path, "top_category": counts.index[0]})
        print(f"  Saved: {path}")
    return saved
