"""
02_train_evaluate.py - Step 2: split by patient, compare models, tune, evaluate, save.

Run:  python 02_train_evaluate.py
Output: outputs/results_*.csv, outputs/*.png, outputs/models/final_model.joblib, gui_info.json
"""
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedGroupKFold,
                                     cross_validate)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier

from common import (CLASS_ORDER, DEMOGRAPHIC_COLS, ID_COL, MODEL_DIR, OUT_DIR, RANDOM_STATE,
                    RAW_FEATURES, TARGET, VOLUME_COLS, BalancedXGB, clean_data, load_raw,
                    make_pipeline)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# 1) DATA + PATIENT-WISE SPLIT
# --------------------------------------------------------------------------
df, _ = clean_data(load_raw())
X = df[RAW_FEATURES]
y = df[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)}).astype(int)
groups = df[ID_COL]

# 80% of patients -> train, 20% of patients -> test. All rows of one patient stay together.
# StratifiedGroupKFold also keeps the class mix similar in both parts.
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
train_idx, test_idx = next(outer.split(X, y, groups))
X_tr, y_tr, g_tr = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
X_te, y_te = X.iloc[test_idx], y.iloc[test_idx]

assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[test_idx])), "patient leakage!"
split_info = {
    "train_rows": len(train_idx), "test_rows": len(test_idx),
    "train_patients": int(g_tr.nunique()), "test_patients": int(groups.iloc[test_idx].nunique()),
    "patients_in_both": 0,
}
print("Split:", split_info)
print("Train class %:", (y_tr.value_counts(normalize=True).sort_index() * 100).round(1).tolist())
print("Test  class %:", (y_te.value_counts(normalize=True).sort_index() * 100).round(1).tolist())
json.dump(split_info, open(OUT_DIR / "split_info.json", "w"), indent=2)

# Group-aware CV inside the training set (used to COMPARE and TUNE models)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv3 = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

# --------------------------------------------------------------------------
# 2) CANDIDATE MODELS
# --------------------------------------------------------------------------
models = {
    "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0),
    "Gaussian Naive Bayes": GaussianNB(),
    "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=25, n_jobs=2),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=50,
                                            class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt",
                                            class_weight="balanced_subsample", n_jobs=2,
                                            random_state=RANDOM_STATE),
    "Extra Trees": ExtraTreesClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt",
                                        class_weight="balanced_subsample", n_jobs=2,
                                        random_state=RANDOM_STATE),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced",
                                                             random_state=RANDOM_STATE),
    "XGBoost": BalancedXGB(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                           colsample_bytree=0.8, tree_method="hist", n_jobs=2,
                           random_state=RANDOM_STATE),
    "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                          max_iter=100, random_state=RANDOM_STATE),
}

scoring = {"accuracy": "accuracy", "balanced_acc": "balanced_accuracy", "macro_f1": "f1_macro"}


def test_metrics(pipe, X_eval, y_eval):
    """All metrics on a given dataset (here: the untouched test patients)."""
    pred = pipe.predict(X_eval)
    proba = pipe.predict_proba(X_eval)
    return {
        "accuracy": accuracy_score(y_eval, pred),
        "balanced_acc": balanced_accuracy_score(y_eval, pred),
        "macro_f1": f1_score(y_eval, pred, average="macro"),
        "weighted_f1": f1_score(y_eval, pred, average="weighted"),
        "roc_auc_ovr": roc_auc_score(y_eval, proba, multi_class="ovr", average="macro"),
        "quad_kappa": cohen_kappa_score(y_eval, pred, weights="quadratic"),
        "within_1_class": float((np.abs(pred - y_eval.values) <= 1).mean()),
    }


# --------------------------------------------------------------------------
# 3) COMPARE ALL MODELS - cross-validation on TRAIN patients only
# --------------------------------------------------------------------------
rows = []
for name, model in models.items():
    t0 = time.time()
    res = cross_validate(make_pipeline(model), X_tr, y_tr, groups=g_tr, cv=cv, scoring=scoring,
                         n_jobs=1)
    rows.append({"model": name,
                 **{f"cv_{k}": res[f"test_{k}"].mean() for k in scoring},
                 **{f"cv_{k}_std": res[f"test_{k}"].std() for k in scoring},
                 "cv_seconds": time.time() - t0})
    print(f"[CV] {name:28s} acc={rows[-1]['cv_accuracy']:.3f} "
          f"bal_acc={rows[-1]['cv_balanced_acc']:.3f} macroF1={rows[-1]['cv_macro_f1']:.3f} "
          f"({rows[-1]['cv_seconds']:.0f}s)", flush=True)
cv_table = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
cv_table.to_csv(OUT_DIR / "results_cv_comparison.csv", index=False)

# --------------------------------------------------------------------------
# 4) TUNE THE TOP MODELS (by CV macro-F1) with random search, patient-wise CV
# --------------------------------------------------------------------------
search_spaces = {
    "Hist Gradient Boosting": {
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_iter": [200, 400, 600],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100],
        "model__l2_regularization": [0.0, 1.0, 10.0],
    },
    "XGBoost": {
        "model__n_estimators": [200, 400, 600],
        "model__max_depth": [4, 6, 8],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__min_child_weight": [1, 5, 20],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
    },
    "Random Forest": {
        "model__n_estimators": [200, 400],
        "model__min_samples_leaf": [3, 5, 10, 20],
        "model__max_features": ["sqrt", 0.5],
        "model__max_depth": [None, 20, 30],
    },
}
candidates = [m for m in cv_table["model"] if m in search_spaces][:2]
print("\nTuning:", candidates, flush=True)

tuned, tuning_rows = {}, []
for name in candidates:
    t0 = time.time()
    search = RandomizedSearchCV(make_pipeline(models[name]), search_spaces[name], n_iter=10,
                                scoring="f1_macro", cv=cv3, random_state=RANDOM_STATE,
                                n_jobs=1, refit=True)
    search.fit(X_tr, y_tr, groups=g_tr)
    tuned[name + " (tuned)"] = search.best_estimator_
    tuning_rows.append({"model": name, "best_cv_macro_f1": search.best_score_,
                        "best_params": json.dumps({k.replace("model__", ""): v
                                                   for k, v in search.best_params_.items()}),
                        "seconds": time.time() - t0})
    print(f"[TUNE] {name}: macroF1={search.best_score_:.3f} {search.best_params_} "
          f"({time.time() - t0:.0f}s)", flush=True)
pd.DataFrame(tuning_rows).to_csv(OUT_DIR / "results_tuning.csv", index=False)

# --------------------------------------------------------------------------
# 5) FINAL CHOICE is made from CV scores ONLY (the test set is not used to choose)
# --------------------------------------------------------------------------
best_tuned_name = max(tuning_rows, key=lambda r: r["best_cv_macro_f1"])["model"] + " (tuned)"
final_name = best_tuned_name
print("\nFinal model chosen by CV macro-F1:", final_name, flush=True)

# --------------------------------------------------------------------------
# 6) TEST on the held-out patients (done once, after the choice)
# --------------------------------------------------------------------------
fitted = {}
test_rows = []
for name, model in models.items():
    pipe = make_pipeline(model).fit(X_tr, y_tr)
    fitted[name] = pipe
    test_rows.append({"model": name, **test_metrics(pipe, X_te, y_te)})
for name, pipe in tuned.items():
    fitted[name] = pipe
    test_rows.append({"model": name, **test_metrics(pipe, X_te, y_te)})
test_table = pd.DataFrame(test_rows).sort_values("macro_f1", ascending=False)
test_table.to_csv(OUT_DIR / "results_test_comparison.csv", index=False)
print("\nTEST results (held-out patients):\n", test_table.round(3).to_string(index=False), flush=True)

# --------------------------------------------------------------------------
# 7) FINAL MODEL: detailed report + plots
# --------------------------------------------------------------------------
final = fitted[final_name]
pred = final.predict(X_te)
proba = final.predict_proba(X_te)

report = classification_report(y_te, pred, target_names=CLASS_ORDER, digits=3)
print("\nClassification report (final model):\n", report)
open(OUT_DIR / "final_classification_report.txt", "w").write(
    f"Final model: {final_name}\n\n{report}")

# Confusion matrix (counts and row-normalised)
cm = confusion_matrix(y_te, pred)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_ORDER,
            yticklabels=CLASS_ORDER, ax=axes[0])
axes[0].set_title("Confusion matrix (counts)")
sns.heatmap(cm / cm.sum(axis=1, keepdims=True), annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, ax=axes[1])
axes[1].set_title("Confusion matrix (row-normalised = recall)")
for ax in axes:
    ax.set_xlabel("Predicted VA group")
    ax.set_ylabel("True VA group")
fig.suptitle(f"{final_name} on held-out patients")
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
plt.close(fig)

# ROC curves (one-vs-rest)
yb = label_binarize(y_te, classes=range(len(CLASS_ORDER)))
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for i, c in enumerate(CLASS_ORDER):
    fpr, tpr, _ = roc_curve(yb[:, i], proba[:, i])
    ax.plot(fpr, tpr, label=f"{c} (AUC {roc_auc_score(yb[:, i], proba[:, i]):.2f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves, one-vs-rest")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "roc_curves.png", dpi=150)
plt.close(fig)

# Model comparison chart (CV vs held-out test)
comp = cv_table.set_index("model")[["cv_macro_f1", "cv_accuracy"]].join(
    test_table.set_index("model")[["macro_f1", "accuracy"]]).dropna()
comp = comp.sort_values("cv_macro_f1")
fig, ax = plt.subplots(figsize=(9, 5.5))
yy = np.arange(len(comp))
ax.barh(yy + 0.2, comp["cv_macro_f1"], 0.4, label="CV macro-F1 (train patients)", color="#4C72B0")
ax.barh(yy - 0.2, comp["macro_f1"], 0.4, label="Test macro-F1 (new patients)", color="#DD8452")
ax.set_yticks(yy)
ax.set_yticklabels(comp.index)
ax.set_xlabel("Macro F1")
ax.set_title("Model comparison")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT_DIR / "model_comparison.png", dpi=150)
plt.close(fig)

# Permutation importance on the raw input columns (what the model really uses)
rng = np.random.RandomState(RANDOM_STATE)
sample = rng.choice(len(X_te), size=min(6000, len(X_te)), replace=False)
pi = permutation_importance(final, X_te.iloc[sample], y_te.iloc[sample], scoring="f1_macro",
                            n_repeats=5, random_state=RANDOM_STATE, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=RAW_FEATURES).sort_values()
imp.to_csv(OUT_DIR / "permutation_importance.csv", header=["macro_f1_drop"])
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(imp.index, imp.values, color="#55A868")
ax.set_xlabel("Drop in macro-F1 when the column is shuffled")
ax.set_title("Feature importance (permutation, test patients)")
fig.tight_layout()
fig.savefig(OUT_DIR / "feature_importance.png", dpi=150)
plt.close(fig)

# --------------------------------------------------------------------------
# 8) SAVE for the GUI: refit on ALL labelled patients (train + test) for deployment
# --------------------------------------------------------------------------
from sklearn.base import clone
deploy_model = clone(final).fit(X, y)
joblib.dump(deploy_model, MODEL_DIR / "final_model.joblib")

gui_info = {
    "model_name": final_name,
    "classes": CLASS_ORDER,
    "test_macro_f1": float(test_table.set_index("model").loc[final_name, "macro_f1"]),
    "test_accuracy": float(test_table.set_index("model").loc[final_name, "accuracy"]),
    "volume_ranges": {c: [float(X[c].quantile(0.001)), float(X[c].quantile(0.999)),
                          float(X[c].median())] for c in VOLUME_COLS},
    "days_range": [int(X["DaysSinceBaseline"].min()), int(X["DaysSinceBaseline"].max())],
    "choices": {c: sorted(X[c].dropna().unique().tolist()) for c in DEMOGRAPHIC_COLS + ["grouped_ethnicity"]},
}
json.dump(gui_info, open(MODEL_DIR / "gui_info.json", "w"), indent=2)
print("\nSaved model + GUI info. DONE.")
