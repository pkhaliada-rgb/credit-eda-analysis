"""
Compiles all EDA findings into a single Markdown report, embedding the
saved figures with brief auto-generated captions.
"""

import os
from datetime import datetime


def build_report(
    report_path,
    df_shape,
    dropped_cols,
    missing_report,
    target_info,
    numeric_results,
    categorical_results,
    numeric_vs_target_results,
    categorical_vs_target_results,
    correlation_result,
    target_col,
):
    lines = []
    lines.append("# Credit EDA Report")
    lines.append(f"\n_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}_\n")

    lines.append("## 1. Dataset Overview")
    lines.append(f"- Final shape after cleaning: **{df_shape[0]:,} rows × {df_shape[1]} columns**")
    if dropped_cols:
        lines.append(f"- Columns dropped for excessive missing data: {len(dropped_cols)} "
                      f"({', '.join(dropped_cols[:10])}{' ...' if len(dropped_cols) > 10 else ''})")

    lines.append("\n## 2. Missing Values (top 10 remaining)")
    if missing_report is not None and not missing_report.empty:
        lines.append("| Column | Missing Count | Missing % |")
        lines.append("|---|---|---|")
        for col, row in missing_report.head(10).iterrows():
            lines.append(f"| {col} | {int(row['missing_count']):,} | {row['missing_pct']:.1f}% |")
    else:
        lines.append("No missing values remain after cleaning.")

    lines.append("\n## 3. Target Variable")
    if target_info:
        lines.append(f"![Target Distribution]({os.path.relpath(target_info['path'], os.path.dirname(report_path))})")
        for cls, pct in target_info["pct"].items():
            label = "Defaulted" if str(cls) == "1" else "Repaid" if str(cls) == "0" else str(cls)
            lines.append(f"- **{target_col} = {cls}** ({label}): {pct}% of applicants")
        pcts = list(target_info["pct"].values())
        if len(pcts) == 2 and max(pcts) / max(min(pcts), 0.01) > 3:
            lines.append(
                "\n> **Note:** the classes are highly imbalanced. Any predictive model built on this "
                "data later should be evaluated with metrics suited to imbalance (e.g. AUC, F1), "
                "not plain accuracy."
            )

    lines.append("\n## 4. Univariate Analysis — Numeric Columns")
    for r in numeric_results:
        rel_path = os.path.relpath(r["path"], os.path.dirname(report_path))
        lines.append(f"\n### {r['column']}")
        lines.append(f"![{r['column']}]({rel_path})")
        lines.append(f"- Mean: {r['mean']:.2f} | Median: {r['median']:.2f} | Std Dev: {r['std']:.2f}")

    lines.append("\n## 5. Univariate Analysis — Categorical Columns")
    for r in categorical_results:
        rel_path = os.path.relpath(r["path"], os.path.dirname(report_path))
        lines.append(f"\n### {r['column']}")
        lines.append(f"![{r['column']}]({rel_path})")
        lines.append(f"- Most common category: **{r['top_category']}**")

    lines.append(f"\n## 6. Bivariate Analysis — Numeric Columns vs. {target_col}")
    for r in numeric_vs_target_results:
        rel_path = os.path.relpath(r["path"], os.path.dirname(report_path))
        lines.append(f"\n### {r['column']} vs. {target_col}")
        lines.append(f"![{r['column']} vs target]({rel_path})")
        means = r["means_by_target"]
        means_str = ", ".join(f"{target_col}={k}: {v:.2f}" for k, v in means.items())
        lines.append(f"- Average {r['column']} by group — {means_str}")

    lines.append(f"\n## 7. Bivariate Analysis — Categorical Columns vs. {target_col}")
    for r in categorical_vs_target_results:
        rel_path = os.path.relpath(r["path"], os.path.dirname(report_path))
        lines.append(f"\n### {r['column']} — Default Rate")
        lines.append(f"![{r['column']} default rate]({rel_path})")
        lines.append(f"- Highest-risk category: **{r['highest_risk_category']}** "
                      f"({r['highest_risk_pct']}% default rate)")

    lines.append("\n## 8. Correlation Heatmap")
    if correlation_result:
        rel_path = os.path.relpath(correlation_result["path"], os.path.dirname(report_path))
        lines.append(f"![Correlation Heatmap]({rel_path})")
        if correlation_result["top_correlated_with_target"]:
            lines.append(f"\nFeatures most correlated with {target_col}:")
            for col, val in correlation_result["top_correlated_with_target"]:
                lines.append(f"- {col}: {val:.3f}")

    lines.append("\n## 9. Summary")
    lines.append(
        "This report covers the standard EDA workflow: cleaning, univariate analysis "
        "(one column at a time), bivariate analysis (each factor against loan default), "
        "and a correlation overview. These findings are the foundation for any predictive "
        "model built afterward — they are not a replacement for one."
    )

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\nReport written to: {report_path}")
