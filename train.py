"""
train.py - trains the final model on data/Train.csv ONLY and saves the best checkpoint.

Model: XGBoost with the hyper-parameters chosen by cross-validation on the training
patients (see outputs_v2/results_tuning.csv), using class-balanced sample weights and
the v2 history features. The checkpoint never sees Test.csv.

(The full 10-model comparison + tuning that produced these settings is in
 02b_train_evaluate_v2.py; this script is the fast, reproducible "fit the winner" step.)

Run:  python train.py
"""
import joblib
import pandas as pd

from common import (BASE_DIR, CLASS_ORDER, RANDOM_STATE, RAW_FEATURES_V2, TARGET,
                    BalancedXGB, make_pipeline)

train = pd.read_csv(BASE_DIR / "data" / "Train.csv")
X = train[RAW_FEATURES_V2]
y = train[TARGET].map({c: i for i, c in enumerate(CLASS_ORDER)}).astype(int)

model = BalancedXGB(
    n_estimators=200, max_depth=8, learning_rate=0.03, min_child_weight=20,
    subsample=0.7, colsample_bytree=0.6, tree_method="hist", n_jobs=2,
    random_state=RANDOM_STATE)
pipe = make_pipeline(model, use_history=True).fit(X, y)

out = BASE_DIR / "checkpoints"
out.mkdir(exist_ok=True)
joblib.dump(pipe, out / "best_model.joblib")
print(f"Trained on {len(train):,} rows / {train['ID'].nunique():,} patients. "
      f"Saved checkpoint -> {out / 'best_model.joblib'}")
