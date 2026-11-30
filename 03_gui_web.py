"""
03_gui_web.py - Step 3 (v2): WEB-BASED GUI (Streamlit) for the AMD Visual Acuity predictor.

Run:
    streamlit run 03_gui_web.py
(run train.py first so checkpoints/best_model.joblib exists)
"""
import json

import joblib
import pandas as pd
import streamlit as st

from common import BASE_DIR, RAW_FEATURES_V2, VOLUME_COLS, PREV_VA_NONE  # noqa: F401 (common needed to unpickle)

OUT_DIR = BASE_DIR / "outputs_v2"
MODEL_PATH = BASE_DIR / "checkpoints" / "best_model.joblib"
INFO_PATH = OUT_DIR / "models" / "gui_info.json"

CLASS_TEXT = {"0-35": "0-35 letters (severe vision loss)",
              "36-52": "36-52 letters (moderate-to-severe loss)",
              "53-69": "53-69 letters (moderate loss)",
              "ge70": "70+ letters (good vision)"}

st.set_page_config(page_title="AMD Visual Acuity Predictor", page_icon="\U0001F441", layout="wide")

st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(128, 128, 128, 0.18);}
    div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px;}
    div.stButton > button[kind="primary"] {min-height: 3rem; font-weight: 650;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(INFO_PATH, encoding="utf-8") as info_file:
        info = json.load(info_file)
    return model, info


def predict_va(model, classes, values):
    row = pd.DataFrame([values], columns=RAW_FEATURES_V2)
    proba = model.predict_proba(row)[0]
    probs = {c: float(p) for c, p in zip(classes, proba)}
    return max(probs, key=probs.get), probs


try:
    model, info = load_model()
except Exception as exc:
    st.error(f"Could not load the trained model from `{MODEL_PATH}`.\n\n"
             f"Run `python train.py` first so the model file exists.\n\n{exc}")
    st.stop()

classes = info["classes"]
choices = info["choices"]
prev_va_choices = info.get("prev_va_choices", [PREV_VA_NONE] + classes)


def set_form_defaults(example=False):
    values = {
        "input_eye": "Right" if example and "Right" in choices["Eye"] else choices["Eye"][0],
        "input_first_eye": ("Right" if example and "Right" in choices["FirstTreatedEye"]
                            else choices["FirstTreatedEye"][0]),
        "input_gender": "Female" if example and "Female" in choices["Gender"] else choices["Gender"][0],
        "input_ethnicity": ("White" if example and "White" in choices["grouped_ethnicity"]
                            else choices["grouped_ethnicity"][0]),
        "input_age": choices["grouped_age"][-1],
        "input_days": 0,
        "input_prev_va": PREV_VA_NONE,
        "input_visit_number": 1,
        "input_days_since_prev": 0,
        "input_d_shrm": 0.0,
        "input_d_rpe": 0.0,
        "input_d_irf": 0.0,
    }
    for column in VOLUME_COLS:
        values[f"input_{column}"] = float(round(info["volume_ranges"][column][2]))
    st.session_state.update(values)


if not st.session_state.get("_form_initialized"):
    set_form_defaults()
    st.session_state["_form_initialized"] = True

st.title("Visual acuity prediction")
st.caption(
    "Estimate a visual acuity group from patient details, OCT scan measurements, "
    "and visit history. This educational tool is not a medical device."
)

with st.sidebar:
    st.subheader("About this model")
    st.write(f"**Model:** {info['model_name']}")
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Test accuracy", f"{info['test_accuracy']:.1%}")
    metric_col2.metric("Macro F1", f"{info['test_macro_f1']:.2f}")
    st.caption("Evaluation used unseen patients. Results are estimates, not a diagnosis.")
    with st.expander("How to use this page"):
        st.markdown(
            "1. Enter the patient and visit details.\n"
            "2. Add OCT volumes in voxels. Typical ranges are shown with each field.\n"
            "3. Choose the previous VA group, or leave it as **None (first visit)**.\n"
            "4. Select **Predict visual acuity** to view the result."
        )
    st.divider()
    st.caption("Want to start over or explore a sample?")
    st.button("Load example values", on_click=set_form_defaults, kwargs={"example": True},
              use_container_width=True)
    st.button("Reset to recommended defaults", on_click=set_form_defaults,
              use_container_width=True)

st.markdown("### Enter visit details")
st.caption("Work through the sections below. Fields marked with ranges show values seen in the training data.")

with st.container(border=True):
    st.markdown("#### 1. Patient and visit")
    st.caption("Use the values recorded for the eye and visit you want to assess.")
    patient_col1, patient_col2 = st.columns(2)
    with patient_col1:
        eye = st.selectbox("Eye being assessed", choices["Eye"], key="input_eye",
                           help="The eye represented by this visit.")
        first_eye = st.selectbox("First treated eye", choices["FirstTreatedEye"], key="input_first_eye",
                                 help="Which eye received treatment first.")
        gender = st.selectbox("Gender", choices["Gender"], key="input_gender")
    with patient_col2:
        ethnicity = st.selectbox("Ethnicity", choices["grouped_ethnicity"], key="input_ethnicity")
        age_group = st.selectbox("Age group", choices["grouped_age"], key="input_age")
        lo, hi = info["days_range"]
        days = st.number_input("Days since baseline", step=1, key="input_days",
                               help=f"Dataset range: {lo:,} to {hi:,} days. Use 0 for the first injection.")

with st.container(border=True):
    st.markdown("#### 2. OCT scan measurements")
    st.caption("Enter the segmented volumes in voxels. Each field starts at a typical value; adjust it to match the scan.")
    first_vol_col, second_vol_col = st.columns(2)
    for left_name, right_name in zip(VOLUME_COLS[:4], VOLUME_COLS[4:]):
        low, high, _ = info["volume_ranges"][left_name]
        with first_vol_col:
            st.number_input(
                f"{left_name} (voxels)",
                min_value=0.0,
                step=100.0,
                format="%.1f",
                key=f"input_{left_name}",
                help=f"Typical training-data range: {low:,.0f} to {high:,.0f} voxels.",
            )
        low, high, _ = info["volume_ranges"][right_name]
        with second_vol_col:
            st.number_input(
                f"{right_name} (voxels)",
                min_value=0.0,
                step=100.0,
                format="%.1f",
                key=f"input_{right_name}",
                help=f"Typical training-data range: {low:,.0f} to {high:,.0f} voxels.",
            )
    st.caption("If your OCT software reports a different unit, convert it to voxels before entering it here.")

with st.container(border=True):
    st.markdown("#### 3. Visit history")
    st.caption("For a first visit, leave the previous VA group set to None. History fields will be disabled.")
    prev_va = st.selectbox("Previous visit's VA group", prev_va_choices, key="input_prev_va")
    is_first_visit = prev_va == PREV_VA_NONE
    history_col1, history_col2 = st.columns(2)
    with history_col1:
        visit_number = st.number_input("Visit number", min_value=1, step=1,
                                       disabled=is_first_visit, key="input_visit_number",
                                       help="Use 1 for the first recorded visit.")
        days_since_prev = st.number_input("Days since previous visit", min_value=0, step=1,
                                          disabled=is_first_visit, key="input_days_since_prev")
        d_shrm = st.number_input("Change in SHRM (current minus previous)", step=10.0,
                                 disabled=is_first_visit, key="input_d_shrm")
    with history_col2:
        d_rpe = st.number_input("Change in RPE (current minus previous)", step=10.0,
                                disabled=is_first_visit, key="input_d_rpe")
        d_irf = st.number_input("Change in IRF (current minus previous)", step=10.0,
                                disabled=is_first_visit, key="input_d_irf")

predict_clicked = st.button("Predict visual acuity", type="primary", use_container_width=True)

if predict_clicked:
    values = {
        "DaysSinceBaseline": int(days), "Eye": eye, "FirstTreatedEye": first_eye, "Gender": gender,
        "grouped_ethnicity": ethnicity, "grouped_age": age_group,
        **{column: st.session_state[f"input_{column}"] for column in VOLUME_COLS},
        "prev_VA": prev_va,
        "visit_number": 1 if is_first_visit else int(visit_number),
        "days_since_prev": 0 if is_first_visit else int(days_since_prev),
        "d_SHRM": 0.0 if is_first_visit else float(d_shrm),
        "d_RPE": 0.0 if is_first_visit else float(d_rpe),
        "d_IRF": 0.0 if is_first_visit else float(d_irf),
    }
    if values["Neurosensory"] < 1_000_000 or values["RPE"] < 100_000:
        st.warning("Neurosensory (>= 1,000,000) and RPE (>= 100,000) are far below any real scan. "
                   "This may indicate a failed segmentation, so the prediction may be unreliable.")

    label, probs = predict_va(model, classes, values)
    with st.container(border=True):
        st.markdown("### Prediction")
        st.metric("Predicted VA group", CLASS_TEXT.get(label, label))
        st.caption("Review the model scores for all groups below. They are estimates, not clinical certainty.")
        for group in classes:
            st.progress(min(max(probs[group], 0.0), 1.0),
                        text=f"{CLASS_TEXT.get(group, group)}: {probs[group]:.1%}")
else:
    st.info("Complete the sections above, then select **Predict visual acuity** to see a result.")
