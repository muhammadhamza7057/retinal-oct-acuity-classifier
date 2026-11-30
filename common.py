"""
common.py - shared code for the whole project (cleaning, feature building, preprocessing).

Everything that must be IDENTICAL in training and in the GUI lives here, so the GUI
transforms user input exactly the same way the model was trained.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "AMD_longitudinal_MEH_v4.csv"
OUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUT_DIR / "models"
EDA_DIR = OUT_DIR / "eda"

RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# Column definitions (names come straight from the dataset README)
# ----------------------------------------------------------------------------
ID_COL = "ID"
TARGET = "grouped_VA"
CLASS_ORDER = ["0-35", "36-52", "53-69", "ge70"]      # worst -> best vision (ETDRS letters)
AGE_ORDER = ["50-59", "60-69", "70-79", "ge80"]

VOLUME_COLS = ["Neurosensory", "RPE", "IRF", "SRF", "SHRM",
               "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED"]
DEMOGRAPHIC_COLS = ["Gender", "grouped_ethnicity", "grouped_age", "Eye", "FirstTreatedEye"]

# The 14 raw inputs the original model needs (ID and the target are NOT features)
RAW_FEATURES = ["DaysSinceBaseline", "Eye", "FirstTreatedEye", "Gender",
                "grouped_ethnicity", "grouped_age"] + VOLUME_COLS

# ----------------------------------------------------------------------------
# HISTORY FEATURES (v2 improvement) -- this dataset is LONGITUDINAL: 3,196 of
# 3,212 patients (99.5%) have 2+ visits, median 31 visits/patient. The original
# model treated every row as if it were an independent, history-free patient
# encounter and ignored this completely. These columns carry the PREVIOUS
# visit's label and key biomarkers forward as extra inputs for the CURRENT
# row. They are computed once, per patient, strictly from past rows (never
# future ones) before the train/test split, so there is no leakage, and they
# are also exactly what the GUI now asks a returning-patient user for.
# A brand-new patient (no prior visit) gets the sentinel "None" / 0 values.
# ----------------------------------------------------------------------------
HISTORY_NUMERIC = ["visit_number", "days_since_prev", "d_SHRM", "d_RPE", "d_IRF"]
HISTORY_CAT = ["prev_VA"]
PREV_VA_NONE = "None (first visit)"
PREV_VA_CHOICES = [PREV_VA_NONE] + CLASS_ORDER

RAW_FEATURES_V2 = RAW_FEATURES + HISTORY_NUMERIC + HISTORY_CAT

# Engineered features (built from the raw inputs inside the pipeline)
ENGINEERED_VOLUMES = ["total_fluid", "total_PED"]
RATIO_COLS = ["fluid_ratio", "rpe_ratio"]
CAT_COLS = ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity", "eye_vs_first"]
CAT_COLS_V2 = CAT_COLS + ["prev_VA"]


# ----------------------------------------------------------------------------
# 1) CLEANING (only used on the training CSV, never on GUI input)
# ----------------------------------------------------------------------------
def load_raw(path=DATA_PATH):
    """Read the CSV. 'NA' / 'NULL' strings become real missing values (NaN)."""
    return pd.read_csv(path)


def clean_data(df):
    """Clean the raw dataframe. Returns (clean_df, log) where log lists every step."""
    log = []

    def record(step, before, after, why):
        log.append({"step": step, "rows_before": before, "rows_after": after,
                    "rows_removed": before - after, "why": why})

    df = df.copy()
    n = len(df)

    # a) exact duplicate rows add no information and would be counted twice
    before = len(df)
    df = df.drop_duplicates()
    record("Remove exact duplicate rows", before, len(df), "identical rows = repeated records")

    # b) demographics are constant for a patient, so a missing value is filled from the
    #    same patient's other rows (uses only that patient's data, so there is no leakage)
    for col in ["Gender", "grouped_ethnicity", "FirstTreatedEye", "grouped_age"]:
        mode_per_id = df.groupby(ID_COL)[col].transform(
            lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
        df[col] = df[col].fillna(mode_per_id)
    log.append({"step": "Fill missing demographics from same patient", "rows_before": len(df),
                "rows_after": len(df), "rows_removed": 0,
                "why": "Gender/ethnicity/first-treated-eye/age group are fixed per patient"})

    # c) rows without the target cannot be used to learn or to test
    before = len(df)
    df = df[df[TARGET].notna()]
    record("Remove rows with missing grouped_VA", before, len(df), "no label to learn from")

    # d) visits with no OCT measurement at all (all 8 volumes missing together)
    before = len(df)
    df = df[df[VOLUME_COLS].notna().all(axis=1)]
    record("Remove rows with missing OCT volumes", before, len(df),
           "all 8 volumes are missing together; imputing would invent the whole scan")

    # e) failed scans: the neurosensory retina normally has ~6 million voxels (median) and the
    #    RPE ~0.5 million. A value below 1M (NSR) or 100k (RPE) is >80% under the median, i.e.
    #    the AI segmentation failed on that scan (the paper also excludes unreliable scans).
    before = len(df)
    df = df[(df["Neurosensory"] >= 1_000_000) & (df["RPE"] >= 100_000)]
    record("Remove failed segmentations (NSR<1M or RPE<100k voxels)", before, len(df),
           "tiny retina/RPE volume = segmentation failure, not a real eye")

    # f) any negative volume is impossible
    before = len(df)
    df = df[(df[VOLUME_COLS] >= 0).all(axis=1)]
    record("Remove negative volumes", before, len(df), "volumes cannot be negative")

    df = df.reset_index(drop=True)
    return df, pd.DataFrame(log)


def add_history_features(df):
    """v2 IMPROVEMENT: carry the patient's own PREVIOUS visit forward as extra inputs.

    Must be called once on the full cleaned table, sorted by (ID, DaysSinceBaseline),
    BEFORE the train/test split. Each new column for a row only looks at that same
    patient's earlier rows -- never later ones -- so this cannot leak test information
    into training, and it is exactly the information a clinician has on hand at a
    follow-up visit (the previous VA group, how long ago that visit was, and how the
    key biomarkers moved since then).

    A patient's first visit has no history: it gets visit_number=1, days_since_prev=0,
    the 3 deltas=0, and prev_VA="None (first visit)" -- the GUI offers the same sentinel.
    """
    df = df.sort_values([ID_COL, "DaysSinceBaseline"], kind="mergesort").reset_index(drop=True)
    g = df.groupby(ID_COL, sort=False)

    df["visit_number"] = g.cumcount() + 1
    prev_days = g["DaysSinceBaseline"].shift(1)
    df["days_since_prev"] = (df["DaysSinceBaseline"] - prev_days).fillna(0)

    for col, new_col in [("SHRM", "d_SHRM"), ("RPE", "d_RPE"), ("IRF", "d_IRF")]:
        prev_val = g[col].shift(1)
        df[new_col] = (df[col] - prev_val).fillna(0)

    prev_va = g[TARGET].shift(1)
    df["prev_VA"] = prev_va.where(prev_va.notna(), PREV_VA_NONE)
    return df


# ----------------------------------------------------------------------------
# 2) FEATURE ENGINEERING (part of the saved pipeline, so the GUI gets it for free)
# ----------------------------------------------------------------------------
def add_features(X):
    """Create extra columns from the raw ones."""
    X = X.copy()
    X["total_fluid"] = X["IRF"] + X["SRF"]                                   # all fluid
    X["total_PED"] = X["Drusenoid_PED"] + X["Serous_PED"] + X["Fibrovascular_PED"]
    X["fluid_ratio"] = X["total_fluid"] / X["Neurosensory"]                  # fluid vs retina size
    X["rpe_ratio"] = X["RPE"] / X["Neurosensory"]

    # Is this row the eye that was treated first, or the other eye?
    same = (X["Eye"] == X["FirstTreatedEye"])
    both = (X["FirstTreatedEye"] == "Both")
    status = np.where(both, "both", np.where(same, "first_treated", "other_eye"))
    status = pd.Series(status, index=X.index).where(X["FirstTreatedEye"].notna() & X["Eye"].notna())
    X["eye_vs_first"] = status
    return X


def build_preprocessor(use_history=False):
    """Imputation + log transform + scaling + encoding. Fitted on training data only.

    use_history=True adds the v2 history columns (visit_number, days_since_prev,
    the 3 biomarker deltas as plain numeric features, and prev_VA as an ORDINAL
    feature using the same worst->best class order as the target, plus the
    "None (first visit)" sentinel at the low end).
    """
    volume_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),  # tames heavy tails
        ("scale", StandardScaler()),
    ])
    plain_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    age_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(categories=[AGE_ORDER])),      # keeps the natural age order
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    numeric_cols = ["DaysSinceBaseline"] + RATIO_COLS
    cat_cols = CAT_COLS
    transformers = [("volumes", volume_pipe, VOLUME_COLS + ENGINEERED_VOLUMES)]

    if use_history:
        numeric_cols = numeric_cols + ["visit_number", "days_since_prev", "d_SHRM", "d_RPE", "d_IRF"]
        prev_va_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value=PREV_VA_NONE)),
            ("ordinal", OrdinalEncoder(categories=[PREV_VA_CHOICES])),  # None=0 ... ge70=4
            ("scale", StandardScaler()),
        ])
        transformers.append(("prev_va", prev_va_pipe, ["prev_VA"]))

    transformers += [
        ("numeric", plain_pipe, numeric_cols),
        ("age", age_pipe, ["grouped_age"]),
        ("categorical", cat_pipe, cat_cols),
    ]
    return ColumnTransformer(transformers)


def make_pipeline(model, use_history=False):
    """raw columns -> engineered features -> preprocessing -> model."""
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("prep", build_preprocessor(use_history=use_history)),
        ("model", model),
    ])


class BalancedXGB(XGBClassifier):
    """XGBoost that automatically gives rare classes a bigger weight (class balancing)."""

    def fit(self, X, y, **kwargs):
        weights = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=weights, **kwargs)
