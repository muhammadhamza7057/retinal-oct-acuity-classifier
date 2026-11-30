# ML Lab Project - AMD Visual Acuity Group Classification (submission)

| Required item | Where it is |
|---|---|
| Train.csv | `data/Train.csv` (92,026 visits, 2,562 patients) |
| Test.csv | `data/Test.csv` (23,010 visits, 650 patients; no patient is in both files) |
| Code implementation | `common.py`, `make_splits.py`, `01_eda_cleaning.py`, `02b_train_evaluate_v2.py` (10-model comparison + tuning), `03_gui_web.py` (web GUI) |
| Train code | `train.py` -> reads `data/Train.csv`, saves `checkpoints/best_model.joblib` |
| Test code | `test.py` -> loads the checkpoint, evaluates on `data/Test.csv` |
| Best checkpoint | `checkpoints/best_model.joblib` (tuned XGBoost, trained on Train.csv only) |
| Project report (IEEE double column) | `report/main.tex` (+ `report/figures/`); `report/Report_preview_layout.pdf` is a quick preview |

## Run
```
pip install -r requirements.txt
python make_splits.py     # (optional) regenerates data/Train.csv and data/Test.csv
python train.py           # fits the model on Train.csv -> checkpoints/best_model.joblib
python test.py            # evaluates on Test.csv: accuracy 0.599, macro-F1 0.547, ROC-AUC 0.816
streamlit run 03_gui_web.py   # web GUI
```
`data/AMD_longitudinal_MEH_v4.csv` is the original dataset. `outputs/` holds the first (no-history) run and
`outputs_v2/` the final run with history features. See `IMPROVEMENTS.md` for the v1 vs v2 comparison.
