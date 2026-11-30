"""
01_eda_cleaning.py - Step 1: look at the raw data, clean it, and draw EDA plots.

Run:  python 01_eda_cleaning.py
Output: outputs/eda/*.png, outputs/cleaning_log.csv, outputs/clean_data.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import (AGE_ORDER, CLASS_ORDER, EDA_DIR, ID_COL, OUT_DIR, TARGET,
                    VOLUME_COLS, clean_data, load_raw)

sns.set_theme(style="whitegrid", context="notebook")
EDA_DIR.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(EDA_DIR / name, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# A) RAW DATA OVERVIEW
# --------------------------------------------------------------------------
raw = load_raw()
print("Raw shape:", raw.shape)
print("Patients (unique ID):", raw[ID_COL].nunique())
print("Exact duplicate rows:", raw.duplicated().sum())
print("\nMissing values per column:\n", raw.isna().sum()[raw.isna().sum() > 0])

# Missing values chart
miss = raw.isna().mean().mul(100).sort_values(ascending=False)
miss = miss[miss > 0]
fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(x=miss.values, y=miss.index, color="#4C72B0", ax=ax)
ax.set_xlabel("Missing (%)")
ax.set_title("Missing values in the raw data")
for i, v in enumerate(miss.values):
    ax.text(v + 0.3, i, f"{v:.1f}%", va="center")
save(fig, "01_missing_values.png")

# Records per patient
per_patient = raw.groupby(ID_COL).size()
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(per_patient, bins=40, ax=ax, color="#55A868")
ax.set_xlabel("Number of rows per patient")
ax.set_title(f"Many rows per patient (median {int(per_patient.median())}) -> split must be by patient")
save(fig, "02_rows_per_patient.png")

# --------------------------------------------------------------------------
# B) CLEANING
# --------------------------------------------------------------------------
df, log = clean_data(raw)
log.to_csv(OUT_DIR / "cleaning_log.csv", index=False)
df.to_csv(OUT_DIR / "clean_data.csv", index=False)
print("\nCleaning log:\n", log.to_string(index=False))
print("\nClean shape:", df.shape, "| patients:", df[ID_COL].nunique())
print("Remaining missing values:\n", df.isna().sum()[df.isna().sum() > 0])

df[TARGET] = pd.Categorical(df[TARGET], categories=CLASS_ORDER, ordered=True)

# --------------------------------------------------------------------------
# C) EDA ON CLEAN DATA
# --------------------------------------------------------------------------
# 1. Target distribution (class imbalance)
fig, ax = plt.subplots(figsize=(6, 4))
counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
sns.barplot(x=counts.index.astype(str), y=counts.values, color="#4C72B0", ax=ax)
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom")
ax.set_xlabel("grouped_VA (ETDRS letters)")
ax.set_ylabel("Rows")
ax.set_title("Target distribution (classes are imbalanced)")
ax.set_ylim(0, counts.max() * 1.18)
save(fig, "03_target_distribution.png")

# 2. Raw volume distributions are very skewed -> log transform
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for ax, col in zip(axes.ravel(), VOLUME_COLS):
    sns.histplot(np.log1p(df[col]), bins=50, ax=ax, color="#C44E52")
    ax.set_title(f"log(1 + {col})")
    ax.set_xlabel("")
fig.suptitle("OCT volumes after log transform (raw values are heavily skewed)", y=1.01)
save(fig, "04_volume_distributions_log.png")

# 3. Volumes by VA group
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, col in zip(axes.ravel(), VOLUME_COLS):
    sns.boxplot(data=df, x=TARGET, y=np.log1p(df[col]), order=CLASS_ORDER, ax=ax,
                palette="viridis", hue=TARGET, legend=False, showfliers=False)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.set_ylabel("log(1 + voxels)")
fig.suptitle("OCT volume by visual-acuity group (outliers hidden)", y=1.01)
save(fig, "05_volumes_by_class.png")

# 4. Correlation heatmap of the log volumes
corr = np.log1p(df[VOLUME_COLS]).corr()
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation between OCT volumes (log scale)")
save(fig, "06_correlation_heatmap.png")

# 4b. Correlation with the target (VA group as 0..3)
tmp = np.log1p(df[VOLUME_COLS]).copy()
tmp["VA_group_code"] = df[TARGET].cat.codes
tmp["DaysSinceBaseline"] = df["DaysSinceBaseline"]
corr_t = tmp.corr(method="spearman")["VA_group_code"].drop("VA_group_code").sort_values()
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(x=corr_t.values, y=corr_t.index, color="#8172B2", ax=ax)
ax.set_title("Spearman correlation with VA group (0 = worst, 3 = best)")
ax.axvline(0, color="k", lw=0.8)
save(fig, "07_correlation_with_target.png")

# 5. Demographics vs VA group (row-normalised stacked bars)
cats = [("grouped_age", AGE_ORDER), ("Gender", None), ("grouped_ethnicity", None), ("Eye", None)]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
for ax, (col, order) in zip(axes, cats):
    ct = pd.crosstab(df[col], df[TARGET], normalize="index")
    if order:
        ct = ct.reindex([o for o in order if o in ct.index])
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis", legend=False, rot=0)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.set_ylabel("Share of rows")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, title="grouped_VA", loc="center right")
fig.tight_layout(rect=[0, 0, 0.93, 1])
fig.savefig(EDA_DIR / "08_demographics_vs_target.png", dpi=150)
plt.close(fig)

# 6. VA group over treatment time
df["time_bin"] = pd.cut(df["DaysSinceBaseline"], [-4000, -1, 90, 180, 365, 730, 1095, 4000],
                        labels=["before", "0-3m", "3-6m", "6-12m", "1-2y", "2-3y", ">3y"])
ct = pd.crosstab(df["time_bin"], df[TARGET], normalize="index")
fig, ax = plt.subplots(figsize=(8, 4.5))
ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis", rot=0)
ax.set_xlabel("Time since first injection")
ax.set_ylabel("Share of rows")
ax.set_title("VA group over time")
ax.legend(title="grouped_VA", bbox_to_anchor=(1.01, 1), loc="upper left")
save(fig, "09_va_over_time.png")

# 7. Outlier summary (IQR rule on the log volumes) - kept, not deleted
rows = []
for col in VOLUME_COLS:
    x = np.log1p(df[col])
    q1, q3 = x.quantile([.25, .75])
    iqr = q3 - q1
    n_out = ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()
    rows.append({"feature": col, "min": df[col].min(), "median": df[col].median(),
                 "max": df[col].max(), "IQR_outliers(log)": n_out,
                 "pct_zero": (df[col] == 0).mean() * 100})
pd.DataFrame(rows).to_csv(OUT_DIR / "outlier_summary.csv", index=False)
print("\nOutlier summary:\n", pd.DataFrame(rows).round(1).to_string(index=False))
print("\nEDA plots saved in", EDA_DIR)
