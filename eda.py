"""
eda.py
------
Part 1 Capstone Project: Data Cleaning & Exploratory Data Analysis

Dataset : Medical Cost Personal Dataset (insurance.csv)
Author  : Capstone Submission
Purpose : Load, clean, analyze, and visualize the insurance dataset,
          producing a cleaned CSV, six saved plots, and printed
          intermediate results for every step of the analysis.

Run with:
    python eda.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Global configuration
# ---------------------------------------------------------------------------
DATA_PATH = "insurance.csv"
PLOTS_DIR = "plots"
CLEANED_DATA_PATH = "cleaned_data.csv"

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", None)


def section(title: str) -> None:
    """Print a formatted section header so console output is easy to scan."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# ---------------------------------------------------------------------------
# Task 1: Load dataset
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    section("TASK 1: LOAD DATASET")
    df = pd.read_csv(path)

    print("\nFirst five rows:")
    print(df.head())

    print(f"\nDataFrame shape: {df.shape[0]} rows, {df.shape[1]} columns")

    print("\nDataFrame dtypes:")
    print(df.dtypes)

    return df


# ---------------------------------------------------------------------------
# Task 2: Missing value analysis
# ---------------------------------------------------------------------------
def missing_value_analysis(df: pd.DataFrame) -> pd.DataFrame:
    section("TASK 2: MISSING VALUE ANALYSIS")

    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df)) * 100

    missing_table = pd.DataFrame(
        {"missing_count": missing_count, "missing_percentage": missing_pct.round(2)}
    ).sort_values("missing_percentage", ascending=False)

    print("\nMissing value table:")
    print(missing_table)

    high_missing_cols = missing_table[missing_table["missing_percentage"] > 20].index.tolist()
    print(f"\nColumns with >20% missing values: {high_missing_cols if high_missing_cols else 'None'}")

    numeric_cols = df.select_dtypes(include=np.number).columns
    fillable_cols = [
        c for c in numeric_cols
        if c not in high_missing_cols and missing_table.loc[c, "missing_count"] > 0
    ]

    for col in fillable_cols:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"Filled missing values in '{col}' using median = {median_val}")

    print(
        "\nWhy median over mean for imputation: the median is robust to outliers and "
        "skewed distributions because it is based on rank/position rather than magnitude. "
        "A few extreme values (e.g. very high medical charges) can pull the mean far from "
        "the 'typical' value, whereas the median stays representative of the central "
        "tendency of the bulk of the data."
    )

    return df


# ---------------------------------------------------------------------------
# Task 3: Duplicate analysis
# ---------------------------------------------------------------------------
def duplicate_analysis(df: pd.DataFrame) -> pd.DataFrame:
    section("TASK 3: DUPLICATE ANALYSIS")

    missing_before = df.isnull().sum().sum()
    duplicates_before = df.duplicated().sum()
    print(f"Duplicate rows before removal: {duplicates_before}")

    df = df.drop_duplicates().reset_index(drop=True)

    missing_after = df.isnull().sum().sum()
    print(f"Duplicate rows removed: {duplicates_before}")
    print(f"Final shape after duplicate removal: {df.shape}")

    print(f"\nTotal missing values before duplicate removal: {missing_before}")
    print(f"Total missing values after duplicate removal:  {missing_after}")

    return df


# ---------------------------------------------------------------------------
# Task 4: Data type correction
# ---------------------------------------------------------------------------
def data_type_correction(df: pd.DataFrame) -> pd.DataFrame:
    section("TASK 4: DATA TYPE CORRECTION")

    mem_before = df.memory_usage(deep=True).sum()
    print(f"Memory usage before conversion: {mem_before / 1024:.2f} KB")

    # 'children' is a count -> should be an integer type, not float, if it has no NaNs.
    if "children" in df.columns:
        df["children"] = pd.to_numeric(df["children"], errors="coerce").astype("Int64")
        print("Converted 'children' to nullable integer type (Int64) using pd.to_numeric(errors='coerce').")

    # Repetitive string / low-cardinality columns -> category dtype
    categorical_candidates = ["sex", "smoker", "region"]
    for col in categorical_candidates:
        if col in df.columns:
            df[col] = df[col].astype("category")
            print(f"Converted '{col}' to category dtype.")

    mem_after = df.memory_usage(deep=True).sum()
    mem_saved = mem_before - mem_after
    print(f"\nMemory usage after conversion: {mem_after / 1024:.2f} KB")
    print(f"Memory saved: {mem_saved / 1024:.2f} KB ({(mem_saved / mem_before) * 100:.2f}%)")

    print("\nUpdated dtypes:")
    print(df.dtypes)

    return df


# ---------------------------------------------------------------------------
# Task 5: Descriptive statistics
# ---------------------------------------------------------------------------
def descriptive_statistics(df: pd.DataFrame) -> pd.Series:
    section("TASK 5: DESCRIPTIVE STATISTICS")

    print("\ndescribe() output:")
    print(df.describe())

    numeric_cols = df.select_dtypes(include=np.number).columns
    skewness = df[numeric_cols].skew().sort_values(key=abs, ascending=False)

    print("\nSkewness per numeric column (sorted by absolute value):")
    print(skewness)

    top_skewed_col = skewness.index[0]
    top_skewed_val = skewness.iloc[0]
    print(f"\nColumn with the highest absolute skew: '{top_skewed_col}' (skew = {top_skewed_val:.4f})")

    print(
        "\nInterpretation:\n"
        "- Positive skew: the distribution has a long right tail; a small number of large "
        "values pull the mean above the median.\n"
        "- Negative skew: the distribution has a long left tail; a small number of small "
        "values pull the mean below the median.\n"
        "- Effect on mean: the mean is sensitive to extreme values in the tail, so it shifts "
        "toward the skewed side.\n"
        "- Effect on median: the median is based on rank order and stays close to the bulk "
        "of typical observations, largely unaffected by extreme values.\n"
        "- Because of this, the median is generally preferred over the mean for imputing "
        "missing values in skewed numeric columns, since it better represents a 'typical' "
        "observation without being distorted by outliers."
    )

    return skewness


# ---------------------------------------------------------------------------
# Task 6: Outlier detection (IQR method)
# ---------------------------------------------------------------------------
def outlier_detection(df: pd.DataFrame, columns: list) -> dict:
    section("TASK 6: OUTLIER DETECTION (IQR METHOD)")

    outlier_summary = {}
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        outlier_count = len(outliers)

        outlier_summary[col] = {
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": outlier_count,
        }

        print(f"\nColumn: {col}")
        print(f"  Q1              = {q1:.4f}")
        print(f"  Q3              = {q3:.4f}")
        print(f"  IQR             = {iqr:.4f}")
        print(f"  Lower bound     = {lower_bound:.4f}")
        print(f"  Upper bound     = {upper_bound:.4f}")
        print(f"  Outlier count   = {outlier_count}")

    print(
        "\nNOTE: Outliers were identified but NOT removed at this stage. "
        "They will be evaluated and handled (e.g. capping, transformation, or removal) "
        "in Part 2 of the capstone, once modeling requirements are known."
    )

    return outlier_summary


# ---------------------------------------------------------------------------
# Task 7: Required visualizations
# ---------------------------------------------------------------------------
def create_visualizations(df: pd.DataFrame, plots_dir: str) -> None:
    section("TASK 7: VISUALIZATIONS")

    os.makedirs(plots_dir, exist_ok=True)
    print(f"Ensured '{plots_dir}/' directory exists.")

    # 1. Line Plot — average charges by age
    plt.figure(figsize=(9, 6))
    avg_charges_by_age = df.groupby("age", observed=True)["charges"].mean().reset_index()
    plt.plot(avg_charges_by_age["age"], avg_charges_by_age["charges"], marker="o", color="#2E86AB")
    plt.title("Average Insurance Charges by Age")
    plt.xlabel("Age")
    plt.ylabel("Average Charges ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "line_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved plots/line_plot.png")

    # 2. Bar Plot — average charges by region
    plt.figure(figsize=(9, 6))
    avg_charges_by_region = (
        df.groupby("region", observed=True)["charges"].mean().sort_values(ascending=False)
    )
    sns.barplot(x=avg_charges_by_region.index, y=avg_charges_by_region.values, hue=avg_charges_by_region.index,
                palette="viridis", legend=False)
    plt.title("Average Insurance Charges by Region")
    plt.xlabel("Region")
    plt.ylabel("Average Charges ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "bar_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved plots/bar_plot.png")

    # 3. Histogram — distribution of charges
    plt.figure(figsize=(9, 6))
    sns.histplot(df["charges"], bins=30, kde=True, color="#A23B72")
    plt.title("Distribution of Insurance Charges")
    plt.xlabel("Charges ($)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "histogram.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved plots/histogram.png")

    # 4. Scatter Plot — bmi vs charges, colored by smoker
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", palette={"yes": "#F18F01", "no": "#2E86AB"})
    plt.title("BMI vs Insurance Charges (by Smoker Status)")
    plt.xlabel("BMI")
    plt.ylabel("Charges ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "scatter_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved plots/scatter_plot.png")

    # 5. Box Plot — charges by smoker status
    plt.figure(figsize=(9, 6))
    sns.boxplot(data=df, x="smoker", y="charges", hue="smoker", palette="Set2", legend=False)
    plt.title("Insurance Charges by Smoker Status")
    plt.xlabel("Smoker")
    plt.ylabel("Charges ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "box_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved plots/box_plot.png")


# ---------------------------------------------------------------------------
# Task 8: Correlation heatmap
# ---------------------------------------------------------------------------
def correlation_heatmap(df: pd.DataFrame, plots_dir: str) -> pd.DataFrame:
    section("TASK 8: CORRELATION HEATMAP (PEARSON)")

    numeric_df = df.select_dtypes(include=np.number)
    corr_matrix = numeric_df.corr(method="pearson")

    print("\nPearson correlation matrix:")
    print(corr_matrix)

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True, cbar_kws={"shrink": 0.8})
    plt.title("Pearson Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved plots/heatmap.png")

    corr_unstacked = corr_matrix.where(~np.eye(len(corr_matrix), dtype=bool)).unstack().dropna()
    corr_unstacked = corr_unstacked.reindex(corr_unstacked.abs().sort_values(ascending=False).index)
    top_pair = corr_unstacked.index[0]
    top_value = corr_unstacked.iloc[0]
    print(f"\nHighest correlated pair: {top_pair[0]} & {top_pair[1]}  (r = {top_value:.4f})")

    print(
        "\nCorrelation vs causation: a strong correlation between two variables does not "
        "prove that one causes the other. There may be a confounding (lurking) variable "
        "influencing both. For example, if 'age' correlates with 'charges', increasing age "
        "may itself raise health risk (a plausible causal link), but variables like 'bmi' or "
        "'smoker' status could also be confounding the relationship, since older individuals "
        "may have different smoking or BMI patterns. Correlation only signals association; "
        "controlled analysis or domain knowledge is required to establish causation."
    )

    return corr_matrix


# ---------------------------------------------------------------------------
# Task 9A: Skew-based imputation check
# ---------------------------------------------------------------------------
def skew_imputation_check(df: pd.DataFrame, skewness: pd.Series) -> pd.DataFrame:
    section("TASK 9A: TWO HIGHEST SKEWED COLUMNS — MEDIAN IMPUTATION CHECK")

    top_two = skewness.index[:2]
    for col in top_two:
        mean_val = df[col].mean()
        median_val = df[col].median()
        skew_val = df[col].skew()
        print(f"\nColumn: {col}")
        print(f"  Mean     = {mean_val:.4f}")
        print(f"  Median   = {median_val:.4f}")
        print(f"  Skewness = {skew_val:.4f}")

        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(median_val)
            print(f"  Filled remaining missing values with median = {median_val:.4f}")

    remaining_na = df[top_two].isnull().sum().sum()
    print(f"\nVerification — remaining missing values in {list(top_two)}: {remaining_na}")

    return df


# ---------------------------------------------------------------------------
# Task 9B: Pearson vs Spearman comparison
# ---------------------------------------------------------------------------
def pearson_vs_spearman(df: pd.DataFrame) -> pd.DataFrame:
    section("TASK 9B: PEARSON VS SPEARMAN CORRELATION COMPARISON")

    numeric_df = df.select_dtypes(include=np.number)
    pearson_matrix = numeric_df.corr(method="pearson")
    spearman_matrix = numeric_df.corr(method="spearman")

    print("\nPearson correlation matrix:")
    print(pearson_matrix)
    print("\nSpearman correlation matrix:")
    print(spearman_matrix)

    cols = numeric_df.columns
    rows = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            p_val = pearson_matrix.loc[c1, c2]
            s_val = spearman_matrix.loc[c1, c2]
            rows.append(
                {
                    "Column 1": c1,
                    "Column 2": c2,
                    "Pearson": round(p_val, 4),
                    "Spearman": round(s_val, 4),
                    "Absolute Difference": round(abs(s_val - p_val), 4),
                }
            )

    diff_table = pd.DataFrame(rows).sort_values("Absolute Difference", ascending=False).reset_index(drop=True)

    print("\nPearson vs Spearman difference table (sorted, top 3 shown):")
    print(diff_table.head(3))

    print(
        "\nInterpretation of top differences:\n"
        "- A large |Spearman - Pearson| gap suggests a non-linear but monotonic relationship "
        "between the two variables — Spearman captures rank-based monotonic association while "
        "Pearson only captures linear association.\n"
        "- A small gap suggests the relationship is close to linear, so both measures agree.\n"
        "- For feature selection where relationships may be non-linear (common in real-world "
        "data such as this insurance dataset), Spearman correlation is generally the more "
        "reliable guide since it does not assume linearity, though both should be considered "
        "alongside domain knowledge."
    )

    return diff_table


# ---------------------------------------------------------------------------
# Task 9C: Grouped aggregation
# ---------------------------------------------------------------------------
def grouped_aggregation(df: pd.DataFrame, categorical_col: str, numeric_col: str) -> pd.DataFrame:
    section("TASK 9C: GROUPED AGGREGATION")

    grouped = df.groupby(categorical_col, observed=True)[numeric_col].agg(["mean", "std", "count"])
    print(f"\nGrouped aggregation of '{numeric_col}' by '{categorical_col}':")
    print(grouped)

    highest_mean_group = grouped["mean"].idxmax()
    highest_std_group = grouped["std"].idxmax()
    ratio = grouped["mean"].max() / grouped["mean"].min()

    print(f"\nHighest mean group: {highest_mean_group} (mean = {grouped['mean'].max():.2f})")
    print(f"Highest std group:  {highest_std_group} (std = {grouped['std'].max():.2f})")
    print(f"Highest mean / lowest mean ratio: {ratio:.2f}")

    print(
        f"\nInterpretation: '{categorical_col}' shows a mean ratio of {ratio:.2f}x between its "
        f"highest and lowest groups. A ratio well above 1 suggests '{categorical_col}' carries "
        f"real predictive signal for '{numeric_col}'. However, the group with the highest "
        f"standard deviation ('{highest_std_group}') shows more internal variability, which can "
        "weaken the reliability of that group's mean as a predictor and may reduce overall "
        "predictive power unless additional features help explain the spread."
    )

    return grouped


# ---------------------------------------------------------------------------
# Task 10: Save cleaned data
# ---------------------------------------------------------------------------
def save_cleaned_data(df: pd.DataFrame, path: str) -> None:
    section("TASK 10: SAVE CLEANED DATA")
    df.to_csv(path, index=False)
    print(f"Cleaned dataset saved to '{path}' with shape {df.shape}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    df = load_data(DATA_PATH)
    df = missing_value_analysis(df)
    df = duplicate_analysis(df)
    df = data_type_correction(df)
    skewness = descriptive_statistics(df)
    outlier_detection(df, columns=["bmi", "charges"])
    create_visualizations(df, PLOTS_DIR)
    correlation_heatmap(df, PLOTS_DIR)
    df = skew_imputation_check(df, skewness)
    pearson_vs_spearman(df)
    grouped_aggregation(df, categorical_col="smoker", numeric_col="charges")
    save_cleaned_data(df, CLEANED_DATA_PATH)

    section("PIPELINE COMPLETE")
    print("All tasks executed successfully. Review console output above and 'plots/' for figures.")


if __name__ == "__main__":
    main()
