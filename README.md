<<<<<<< HEAD
# AMD Visual Acuity Group Classification (Machine Learning Lab Project)

Goal: predict `grouped_VA` (0-35, 36-52, 53-69, ge70 ETDRS letters) from OCT biomarkers + patient data.

## How to run
    pip install -r requirements.txt
    python 01_eda_cleaning.py       # cleaning + EDA plots   -> outputs/eda/
    python 02_train_evaluate.py     # models, tuning, test   -> outputs/, outputs/models/ (~20 min)
    python 03_gui.py                # the GUI (needs the model from step 2)

## The pipeline in plain words
1. **Clean** (`common.clean_data`): remove 577 duplicate rows; fill missing demographics from the same
   patient; drop rows with no label (27,609); drop visits with no OCT scan (26,198); drop 296 failed
   scans (retina volume far too small). Result: 115,036 rows, 3,212 patients (see outputs/cleaning_log.csv).
2. **Features** (`common.add_features`): total fluid (IRF+SRF), total PED, fluid/retina ratio,
   RPE/retina ratio, and whether the row is the first-treated eye. `ID` is never a feature.
3. **Preprocess** (`common.build_preprocessor`): median imputation, log(1+x) on volumes (they are very
   skewed), scaling, ordered encoding for age group, one-hot for the other categories.
   It lives inside a Pipeline, so it is fitted on training data only (no leakage).
4. **Split by patient**: 80% of patients train, 20% test (no patient in both). The brief forbids a random
   row split because one patient has ~35 rows; mixing them would give fake high accuracy.
5. **Compare** 10 models with 5-fold patient-wise cross-validation (StratifiedGroupKFold).
   Class imbalance handled with class weights. Main metric: macro-F1 (treats all 4 classes equally).
6. **Tune** the two best (XGBoost, HistGradientBoosting) with random search; choose the final model
   from CV scores only; evaluate ONCE on the untouched test patients.
7. **GUI**: Tkinter form -> same saved pipeline -> predicted class + probability per class.

## Where the paper helps
Moraes et al. (2024) is the source of this data. It explains the biomarkers (IRF/SRF = fluid, SHRM,
PED, NSR, RPE), why volumes fall during treatment, and that second-treated eyes start with better
vision. We used that for the "first-treated vs other eye" feature and to justify dropping failed scans.
It does not contain a classification model, so model choice here is our own comparison.
=======
# retinal-oct-acuity-classifier
End-to-end ophthalmology ML classification system (XGBoost + Streamlit GUI) for predicting visual acuity stages from longitudinal OCT retinal scans.
>>>>>>> origin/main
