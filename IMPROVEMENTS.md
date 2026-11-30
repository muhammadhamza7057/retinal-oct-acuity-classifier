# v2 Improvements — AMD Visual Acuity Group Classification

This document explains what changed from the original submission (v1) to this
improved version (v2), why, and what the numbers actually show. Both group
members should be able to explain every part of this for the viva.

## 1. What was weak in v1, and why

Looking at `outputs/final_classification_report.txt` and
`outputs/permutation_importance.csv` from the original run:

- **Macro-F1 was only 0.484** (accuracy 53.3%) on held-out patients — barely
  above the models that weren't even tuned, and the gap between the best
  model (XGBoost tuned) and a simple Logistic Regression (macro-F1 0.456) was
  small. Tuning and trying 10 different algorithms had nearly hit a ceiling.
- **Class `36-52` was almost unusable**: precision 0.232, recall 0.387,
  F1 0.290 — far below the other 3 classes. The model was essentially
  guessing on this class.
- **The real cause**: `AMD_longitudinal_MEH_v4.csv` is a **longitudinal**
  dataset — 3,196 of 3,212 patients (99.5%) have **2 or more visits**, with a
  **median of 31 visits per patient** — but v1's pipeline treated every row
  as an independent, history-free patient encounter. It threw away exactly
  the information a real clinician would have on hand: *how was this patient
  doing last time, and how have things moved since then?*
- Permutation importance in v1 also showed the PED features (Drusenoid,
  Serous, Fibrovascular) contributing almost nothing (near-zero or
  slightly negative importance) — mostly noise for this model.

## 2. What v2 changes

**Only the feature set changes** — same models, same patient-wise
`StratifiedGroupKFold` split, same "choose the final model by CV score only,
touch the test set once" discipline as v1, so the comparison below is a fair,
like-for-like test of whether history helps (see `common.add_history_features`
and `02b_train_evaluate_v2.py`).

Five new columns are added, computed **only from each patient's own earlier
visits** (so there is no leakage across the train/test patient split, and no
future information is ever used):

| New feature | What it is |
|---|---|
| `prev_VA` | The patient's VA group at their previous recorded visit (or `"None (first visit)"` if this is their first visit) |
| `visit_number` | 1, 2, 3, ... — which visit this is for the patient |
| `days_since_prev` | Days since that previous visit |
| `d_SHRM`, `d_RPE`, `d_IRF` | Change (current − previous) in the 3 biomarkers v1's own permutation importance had flagged as most predictive |

This is also a **more clinically realistic product**: a retina clinic almost
never sees a patient's OCT scan completely out of context — they have the
chart. The GUI (`03_gui_web.py`) asks for this history directly, with a
"None (first visit)" option for a genuinely new patient.

## 3. Results: before vs after

| Metric (held-out test patients) | v1 (original) | v2 (with history) | Change |
|---|---|---|---|
| Accuracy | 0.533 | 0.599 | **+6.6 pts** |
| Macro-F1 | 0.484 | 0.547 | **+6.3 pts** |
| Weighted F1 | 0.548 | 0.606 | +5.8 pts |
| ROC-AUC (OvR) | 0.773 | 0.816 | +4.3 pts |
| Quadratic weighted kappa | 0.609 | 0.642 | +3.3 pts |
| Within-1-class accuracy | 0.878 | 0.883 | +0.5 pts |
| Class `36-52` F1 | 0.290 | 0.358 | **+6.8 pts** |

Final model both times: **XGBoost (tuned)**, chosen purely by cross-validated
macro-F1 on the training patients, exactly as in v1 — only its inputs grew.

**Permutation importance in v2** confirms the hypothesis directly:
`prev_VA` has an importance of **0.122** (macro-F1 drop when shuffled) —
by far the single most useful feature in the whole model, more than 3× the
next-best (`Eye`, 0.035). `d_SHRM` and `days_since_prev` also rank above most
of the original raw biomarkers. See `outputs_v2/feature_importance.png` and
`outputs_v2/permutation_importance.csv`.

## 4. How this compares to published work

The dataset's source paper, **Moraes et al. (2024), *Ophthalmology Science*
(DOI: 10.1016/j.xops.2024.100570)**, does *not* build a VA classifier at all —
it's a longitudinal biomarker study (linear mixed-effects models on OCT
volumes over time), so there is no published accuracy/F1 number to compare
against directly for this exact task; the README is correct that "model
choice here is our own comparison."

The closest published benchmark for *predicting visual-acuity outcome
categories from longitudinal clinic data* is:

> Baumann et al., **"Visual acuity prediction on real-life patient data using a
> machine learning based multistage system"** (arXiv:2204.11970 /
> *Scientific Reports*). They classify VA **progression** into 3 groups
> ("winners" / "stabilizers" / "losers") using **≥4 prior VA exams** plus OCT
> biomarkers, and report **69% macro-F1**, versus ophthalmologists at
> 50–58% macro-F1 on the same task.

That system's single biggest input is exactly what v1 was missing: **a
patient's own VA history**. Our v2 macro-F1 (0.547) is lower than their 0.69,
but that is expected and explainable, not a weakness to hide in the report:

- They predict a **3-class trend** (improving/stable/worsening) using **4+**
  past VA readings; we predict a harder **4-class absolute VA band** from
  typically just **1** previous visit.
- Their 3 classes are closer to balanced by construction; our `36-52` class
  is a genuine minority class (11.6% of test rows) sitting between two much
  larger neighbours, which is intrinsically harder.
- This is a legitimate point to make in the report: **"VA history is the
  dominant signal in both studies, and the literature's benchmark supports
  using it — the lower absolute macro-F1 here reflects a harder, more
  fine-grained classification target, not a weaker method."**

## 5. Further improvement ideas (if you want to push further before submitting)

- Try **more than 1 previous visit** of history (e.g. VA 2 visits ago, a
  short rolling average/slope of SHRM over the last 3 visits) — the paper
  above uses 4+.
- An **ordinal classification** method (e.g. CORAL/CORN, or an
  ordinal-logistic baseline) instead of plain multi-class, since the 4
  classes have a natural worst→best order — plain multi-class ignores that
  a `36-52`→`53-69` mistake is less wrong than `36-52`→`ge70`.
- Try merging `36-52` and `53-69` into one "moderate" class if the clinical
  question allows it — v1/v2's confusion matrices both show most of this
  class's errors land in its two neighbours, not far away.
- LightGBM/CatBoost as two more gradient-boosting candidates alongside
  XGBoost/HistGB.

## 6. Running the improved project

```
pip install -r requirements.txt
pip install streamlit
python 01_eda_cleaning.py          # unchanged from v1
python 02b_train_evaluate_v2.py    # NEW: trains v2 with history features -> outputs_v2/
streamlit run 03_gui_web.py        # NEW: web-based GUI (replaces 03_gui.py/Tkinter)
```

`03_gui.py` (the original Tkinter desktop app) and `02_train_evaluate.py` (v1
training) are both kept unchanged, so you can still show the "before" state
and the full comparison in your report/viva.
