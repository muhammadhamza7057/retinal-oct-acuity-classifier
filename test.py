"""
test.py - loads the saved checkpoint and evaluates it on data/Test.csv (unseen patients).

Run:  python test.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score)

from common import BASE_DIR, CLASS_ORDER, RAW_FEATURES_V2, TARGET

test = pd.read_csv(BASE_DIR / "data" / "Test.csv")
X = test[RAW_FEATURES_V2]
y = test[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)}).astype(int)

model = joblib.load(BASE_DIR / "checkpoints" / "best_model.joblib")
pred = model.predict(X)
proba = model.predict_proba(X)

print(f"Test rows: {len(test):,}  |  patients: {test['ID'].nunique():,}")
print(f"Accuracy           : {accuracy_score(y, pred):.3f}")
print(f"Balanced accuracy  : {balanced_accuracy_score(y, pred):.3f}")
print(f"Macro F1           : {f1_score(y, pred, average='macro'):.3f}")
print(f"Weighted F1        : {f1_score(y, pred, average='weighted'):.3f}")
print(f"ROC-AUC (OvR)      : {roc_auc_score(y, proba, multi_class='ovr', average='macro'):.3f}")
print(f"Quadratic kappa    : {cohen_kappa_score(y, pred, weights='quadratic'):.3f}")
print(f"Within 1 class     : {(np.abs(pred - y.values) <= 1).mean():.3f}\n")
print(classification_report(y, pred, target_names=CLASS_ORDER, digits=3))
print("Confusion matrix (rows = true, cols = predicted):")
print(confusion_matrix(y, pred))
