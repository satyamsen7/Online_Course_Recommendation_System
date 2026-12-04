"""Exploratory data analysis: saves summary stats and plots to outputs/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data_prep import load_raw, NUMERIC_COLS, CATEGORICAL_COLS

OUT_PLOTS = Path(__file__).resolve().parent.parent / "outputs" / "plots"
OUT_METRICS = Path(__file__).resolve().parent.parent / "outputs" / "metrics"


def run_eda() -> None:
    df = load_raw()

    summary = df.describe(include="all").transpose()
    summary.to_csv(OUT_METRICS / "summary_stats.csv")

    sns.set_theme(style="whitegrid")

    # Rating distribution
    plt.figure(figsize=(7, 4))
    sns.histplot(df["rating"], bins=20, kde=True)
    plt.title("Rating Distribution")
    plt.tight_layout()
    plt.savefig(OUT_PLOTS / "rating_distribution.png", dpi=120)
    plt.close()

    # Correlation heatmap of numeric columns
    plt.figure(figsize=(8, 6))
    corr = df[NUMERIC_COLS + ["rating"]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUT_PLOTS / "correlation_heatmap.png", dpi=120)
    plt.close()

    # Rating by difficulty level
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="difficulty_level", y="rating")
    plt.title("Rating by Difficulty Level")
    plt.tight_layout()
    plt.savefig(OUT_PLOTS / "rating_by_difficulty.png", dpi=120)
    plt.close()

    # Enrollment vs price scatter
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df.sample(min(5000, len(df)), random_state=42),
                     x="course_price", y="enrollment_numbers", hue="certification_offered", alpha=0.5)
    plt.title("Enrollment vs Price")
    plt.tight_layout()
    plt.savefig(OUT_PLOTS / "enrollment_vs_price.png", dpi=120)
    plt.close()

    print(f"EDA complete. Plots saved to {OUT_PLOTS}, stats saved to {OUT_METRICS}")


if __name__ == "__main__":
    run_eda()
