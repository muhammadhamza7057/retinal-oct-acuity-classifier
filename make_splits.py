"""
make_splits.py - writes data/Train.csv and data/Test.csv (the files the submission requires).

Same cleaning, same history features and the SAME patient-wise split as
02b_train_evaluate_v2.py (StratifiedGroupKFold, 5 folds, seed 42, first fold = test),
so every patient appears in exactly one of the two files.

Run:  python make_splits.py
"""
import json

from sklearn.model_selection import StratifiedGroupKFold

from common import (BASE_DIR, CLASS_ORDER, ID_COL, RANDOM_STATE, RAW_FEATURES_V2, TARGET,
                    add_history_features, clean_data, load_raw)

df, _ = clean_data(load_raw())
df = add_history_features(df)
y = df[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)}).astype(int)

splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(df[RAW_FEATURES_V2], y, df[ID_COL]))

cols = [ID_COL] + RAW_FEATURES_V2 + [TARGET]
train, test = df.iloc[train_idx][cols], df.iloc[test_idx][cols]
assert set(train[ID_COL]).isdisjoint(set(test[ID_COL])), "patient leakage between Train and Test!"

train.to_csv(BASE_DIR / "data" / "Train.csv", index=False)
test.to_csv(BASE_DIR / "data" / "Test.csv", index=False)
info = {"train_rows": len(train), "test_rows": len(test),
        "train_patients": int(train[ID_COL].nunique()), "test_patients": int(test[ID_COL].nunique()),
        "patients_in_both": 0}
print(info)
json.dump(info, open(BASE_DIR / "data" / "split_info.json", "w"), indent=2)
