"""
clean_and_visualize.py
=============================================
Data Cleaning & Visualization on the Titanic Dataset

Covers the full preprocessing + storytelling workflow:
    1. Inspect raw data (missing values, duplicates, outliers)
    2. Clean it (imputation, duplicate removal, outlier handling)
    3. Visualize key insights in an eight-panel dashboard
    4. Save a cleaned dataset + individual charts + a summary report

Usage:
    python src/clean_and_visualize.py

Outputs (written to results/):
    - dashboard.png              (8-panel overview)
    - missing_values.png
    - outlier_boxplots.png
    - survival_by_class.png
    - survival_by_sex.png
    - age_distribution.png
    - correlation_heatmap.png
    - cleaning_report.txt
    data/titanic_cleaned.csv
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "titanic_raw.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "data", "titanic_cleaned.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

report_lines = []


def log(line):
    print(line)
    report_lines.append(line)


def inspect_raw(df):
    log("=" * 55)
    log("STEP 1: RAW DATA INSPECTION")
    log("=" * 55)
    log(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")

    log("\nMissing values per column:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(1)
    for col in df.columns:
        if missing[col] > 0:
            log(f"  {col}: {missing[col]} missing ({missing_pct[col]}%)")

    dupes = df.duplicated().sum()
    log(f"\nExact duplicate rows: {dupes}")

    log("\nOutlier scan (IQR method) on numeric columns:")
    for col in ["Age", "Fare", "SibSp", "Parch"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        log(f"  {col}: {n_outliers} outliers outside [{lower:.1f}, {upper:.1f}]")


def clean_data(df):
    log("\n" + "=" * 55)
    log("STEP 2: CLEANING")
    log("=" * 55)
    df = df.copy()

    # --- Duplicates ---
    before = len(df)
    df = df.drop_duplicates()
    log(f"Removed {before - len(df)} duplicate rows")

    # --- Missing values ---
    age_median = df["Age"].median()
    df["Age"] = df["Age"].fillna(age_median)
    log(f"Filled {df['Age'].isnull().sum()} remaining Age nulls with median ({age_median})")

    embarked_mode = df["Embarked"].mode()[0]
    df["Embarked"] = df["Embarked"].fillna(embarked_mode)
    log(f"Filled missing Embarked with mode ('{embarked_mode}')")

    # Cabin has too many missing values (~77%) to impute meaningfully;
    # convert to a binary "HasCabin" flag instead of dropping the signal entirely
    df["HasCabin"] = df["Cabin"].notnull().astype(int)
    df = df.drop(columns=["Cabin"])
    log("Converted 'Cabin' (77% missing) into binary 'HasCabin' flag instead of imputing")

    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # --- Outliers: cap Fare at 99th percentile instead of dropping rows ---
    fare_cap = df["Fare"].quantile(0.99)
    n_capped = (df["Fare"] > fare_cap).sum()
    df["Fare"] = df["Fare"].clip(upper=fare_cap)
    log(f"Capped {n_capped} extreme Fare values at the 99th percentile ({fare_cap:.2f})")

    # Age outliers: Titanic had legitimate infants and elderly passengers,
    # so cap rather than remove (removing would lose real, valid data)
    age_cap = df["Age"].quantile(0.995)
    n_age_capped = (df["Age"] > age_cap).sum()
    df["Age"] = df["Age"].clip(upper=age_cap)
    log(f"Capped {n_age_capped} extreme Age values at the 99.5th percentile ({age_cap:.1f})")

    log(f"\nFinal cleaned shape: {df.shape[0]} rows x {df.shape[1]} columns")
    log(f"Remaining nulls: {df.isnull().sum().sum()}")

    return df


def build_dashboard(df, out_path):
    """Eight-panel overview dashboard."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))

    # 1. Survival counts
    sns.countplot(data=df, x="Survived", ax=axes[0, 0], palette=["#dc2626", "#16a34a"])
    axes[0, 0].set_title("Survival Counts")
    axes[0, 0].set_xticklabels(["Died", "Survived"])

    # 2. Survival by class
    sns.barplot(data=df, x="Pclass", y="Survived", ax=axes[0, 1], palette="Blues_d")
    axes[0, 1].set_title("Survival Rate by Class")
    axes[0, 1].set_ylabel("Survival Rate")

    # 3. Survival by sex
    sns.barplot(data=df, x="Sex", y="Survived", ax=axes[0, 2], palette="RdPu")
    axes[0, 2].set_title("Survival Rate by Sex")
    axes[0, 2].set_ylabel("Survival Rate")

    # 4. Age distribution
    sns.histplot(df["Age"], bins=30, kde=True, ax=axes[0, 3], color="#7c3aed")
    axes[0, 3].set_title("Age Distribution")

    # 5. Fare distribution
    sns.histplot(df["Fare"], bins=30, kde=True, ax=axes[1, 0], color="#0891b2")
    axes[1, 0].set_title("Fare Distribution (capped)")

    # 6. Embarked counts
    sns.countplot(data=df, x="Embarked", ax=axes[1, 1], palette="Set2")
    axes[1, 1].set_title("Passengers by Embarkation Port")

    # 7. Age vs Fare, colored by survival
    sns.scatterplot(data=df, x="Age", y="Fare", hue="Survived", alpha=0.6, ax=axes[1, 2],
                     palette=["#dc2626", "#16a34a"])
    axes[1, 2].set_title("Age vs Fare by Survival")

    # 8. Family size vs survival
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    sns.barplot(data=df, x="FamilySize", y="Survived", ax=axes[1, 3], palette="YlOrRd")
    axes[1, 3].set_title("Survival Rate by Family Size")
    axes[1, 3].set_ylabel("Survival Rate")

    plt.suptitle("Titanic Dataset — Exploratory Dashboard", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def build_supporting_charts(df):
    # Missing values chart (on the ORIGINAL raw data, loaded fresh)
    raw = pd.read_csv(RAW_PATH)
    missing = raw.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=True)
    plt.figure(figsize=(7, 4))
    missing.plot(kind="barh", color="#dc2626", edgecolor="black")
    plt.title("Missing Values by Column (Raw Data)")
    plt.xlabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "missing_values.png"), bbox_inches="tight")
    plt.close()

    # Outlier boxplots (before capping) vs raw
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    sns.boxplot(y=raw["Age"].dropna(), ax=axes[0], color="#f97316")
    axes[0].set_title("Age — Raw (with outliers)")
    sns.boxplot(y=raw["Fare"], ax=axes[1], color="#f97316")
    axes[1].set_title("Fare — Raw (with outliers)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "outlier_boxplots.png"), bbox_inches="tight")
    plt.close()

    # Survival by class (standalone)
    plt.figure(figsize=(6, 5))
    sns.barplot(data=df, x="Pclass", y="Survived", palette="Blues_d")
    plt.title("Survival Rate by Passenger Class")
    plt.ylabel("Survival Rate")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "survival_by_class.png"), bbox_inches="tight")
    plt.close()

    # Survival by sex (standalone)
    plt.figure(figsize=(6, 5))
    sns.barplot(data=df, x="Sex", y="Survived", palette="RdPu")
    plt.title("Survival Rate by Sex")
    plt.ylabel("Survival Rate")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "survival_by_sex.png"), bbox_inches="tight")
    plt.close()

    # Age distribution (standalone)
    plt.figure(figsize=(7, 5))
    sns.histplot(df["Age"], bins=30, kde=True, color="#7c3aed")
    plt.title("Age Distribution (cleaned)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "age_distribution.png"), bbox_inches="tight")
    plt.close()

    # Correlation heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap (Cleaned Data)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "correlation_heatmap.png"), bbox_inches="tight")
    plt.close()


def main():
    df = pd.read_csv(RAW_PATH)
    inspect_raw(df)
    cleaned = clean_data(df)

    # Re-encode Sex/Survived as labels for readable plots, keep a numeric copy too
    plot_df = cleaned.copy()
    plot_df["Sex"] = plot_df["Sex"]  # keep as-is (male/female strings) for chart labels

    build_dashboard(plot_df, os.path.join(RESULTS_DIR, "dashboard.png"))
    build_supporting_charts(plot_df)

    cleaned.to_csv(CLEAN_PATH, index=False)
    log(f"\nCleaned dataset saved to: {CLEAN_PATH}")

    with open(os.path.join(RESULTS_DIR, "cleaning_report.txt"), "w") as f:
        f.write("\n".join(report_lines))

    print(f"\nAll outputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
