"""
03_gui.py - Step 3: desktop GUI (Tkinter) that predicts the Visual Acuity group (grouped_VA).

Run:  python 03_gui.py        (run 02_train_evaluate.py first so the model file exists)
"""
import json
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import pandas as pd

from common import MODEL_DIR, RAW_FEATURES, VOLUME_COLS  # noqa: F401  (common is needed to load the model)

MODEL_PATH = MODEL_DIR / "final_model.joblib"
INFO_PATH = MODEL_DIR / "gui_info.json"

# Human-readable text for the 4 classes (ETDRS letters read on the chart)
CLASS_TEXT = {"0-35": "0-35 letters (severe vision loss)",
              "36-52": "36-52 letters (moderate-to-severe loss)",
              "53-69": "53-69 letters (moderate loss)",
              "ge70": "70+ letters (good vision)"}


def load_model():
    return joblib.load(MODEL_PATH), json.load(open(INFO_PATH))


def predict_va(model, classes, values):
    """values = dict with the 14 raw columns. Returns (predicted_label, {label: probability})."""
    row = pd.DataFrame([values], columns=RAW_FEATURES)
    proba = model.predict_proba(row)[0]
    probs = {c: float(p) for c, p in zip(classes, proba)}
    return max(probs, key=probs.get), probs


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AMD Visual Acuity Group Predictor")
        self.geometry("900x640")
        self.minsize(860, 600)
        try:
            self.model, self.info = load_model()
        except Exception as exc:  # model missing -> explain clearly
            messagebox.showerror("Model not found",
                                 f"Could not load the trained model.\nRun 02_train_evaluate.py first.\n\n{exc}")
            self.destroy()
            raise SystemExit(1)
        self.classes = self.info["classes"]
        self.vars = {}
        self._build()

    # ---------------------------------------------------------------- layout
    def _build(self):
        style = ttk.Style(self)
        style.configure("Title.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("Result.TLabel", font=("Segoe UI", 13, "bold"))
        style.configure("Hint.TLabel", foreground="#666666")

        ttk.Label(self, text="Visual Acuity (VA) Group Prediction - wet AMD OCT biomarkers",
                  style="Title.TLabel").pack(anchor="w", padx=16, pady=(12, 2))
        ttk.Label(self, text="Enter the patient and OCT values, then press Predict. "
                             "Volumes are in voxels, as in the dataset.",
                  style="Hint.TLabel").pack(anchor="w", padx=16, pady=(0, 8))

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=16)

        # ---- left: patient info
        left = ttk.LabelFrame(body, text="Patient information")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=4)
        ch = self.info["choices"]
        fields = [("Eye", "Eye", ch["Eye"]),
                  ("FirstTreatedEye", "First treated eye", ch["FirstTreatedEye"]),
                  ("Gender", "Gender", ch["Gender"]),
                  ("grouped_ethnicity", "Ethnicity", ch["grouped_ethnicity"]),
                  ("grouped_age", "Age group", ch["grouped_age"])]
        for r, (key, label, options) in enumerate(fields):
            ttk.Label(left, text=label).grid(row=r, column=0, sticky="w", padx=8, pady=6)
            var = tk.StringVar()
            ttk.Combobox(left, textvariable=var, values=options, state="readonly",
                         width=22).grid(row=r, column=1, padx=8, pady=6)
            self.vars[key] = var
        r = len(fields)
        ttk.Label(left, text="Days since baseline").grid(row=r, column=0, sticky="w", padx=8, pady=6)
        var = tk.StringVar()
        ttk.Entry(left, textvariable=var, width=24).grid(row=r, column=1, padx=8, pady=6)
        self.vars["DaysSinceBaseline"] = var
        lo, hi = self.info["days_range"]
        ttk.Label(left, text=f"integer, seen in data: {lo} to {hi} (0 = first injection)",
                  style="Hint.TLabel", wraplength=300).grid(row=r + 1, column=0, columnspan=2,
                                                           sticky="w", padx=8)

        # ---- right: OCT volumes
        right = ttk.LabelFrame(body, text="OCT biomarkers (voxels)")
        right.grid(row=0, column=1, sticky="nsew", pady=4)
        for r, col in enumerate(VOLUME_COLS):
            lo, hi, med = self.info["volume_ranges"][col]
            ttk.Label(right, text=col).grid(row=r, column=0, sticky="w", padx=8, pady=5)
            var = tk.StringVar()
            ttk.Entry(right, textvariable=var, width=18).grid(row=r, column=1, padx=8, pady=5)
            ttk.Label(right, text=f"typical {lo:,.0f} - {hi:,.0f}", style="Hint.TLabel").grid(
                row=r, column=2, sticky="w", padx=4)
            self.vars[col] = var
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)

        # ---- buttons
        buttons = ttk.Frame(self)
        buttons.pack(fill="x", padx=16, pady=8)
        ttk.Button(buttons, text="Predict", command=self.on_predict).pack(side="left")
        ttk.Button(buttons, text="Fill example (typical values)", command=self.fill_example).pack(
            side="left", padx=8)
        ttk.Button(buttons, text="Clear", command=self.clear).pack(side="left")

        # ---- result
        result = ttk.LabelFrame(self, text="Prediction")
        result.pack(fill="x", padx=16, pady=(0, 10))
        self.result_label = ttk.Label(result, text="No prediction yet", style="Result.TLabel")
        self.result_label.pack(anchor="w", padx=10, pady=(8, 4))
        self.bars = {}
        for c in self.classes:
            row = ttk.Frame(result)
            row.pack(fill="x", padx=10, pady=2)
            ttk.Label(row, text=CLASS_TEXT.get(c, c), width=42).pack(side="left")
            bar = ttk.Progressbar(row, maximum=100, length=300)
            bar.pack(side="left", padx=6)
            pct = ttk.Label(row, text="-", width=7)
            pct.pack(side="left")
            self.bars[c] = (bar, pct)
        ttk.Label(result, text=(f"Model: {self.info['model_name']} | accuracy on unseen patients "
                                f"{self.info['test_accuracy']:.1%}, macro-F1 {self.info['test_macro_f1']:.2f}. "
                                "Educational tool, not a medical device."),
                  style="Hint.TLabel", wraplength=840).pack(anchor="w", padx=10, pady=(4, 8))

    # --------------------------------------------------------------- actions
    def fill_example(self):
        for col in VOLUME_COLS:
            self.vars[col].set(f"{self.info['volume_ranges'][col][2]:.0f}")
        self.vars["DaysSinceBaseline"].set("0")
        defaults = {"Eye": "Right", "FirstTreatedEye": "Right", "Gender": "Female",
                    "grouped_ethnicity": "White", "grouped_age": "ge80"}
        for k, v in defaults.items():
            self.vars[k].set(v)

    def clear(self):
        for var in self.vars.values():
            var.set("")
        self.result_label.config(text="No prediction yet")
        for bar, pct in self.bars.values():
            bar["value"] = 0
            pct.config(text="-")

    def read_inputs(self):
        """Read and validate the form. Raises ValueError with a friendly message."""
        values = {}
        for key in ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity", "grouped_age"]:
            v = self.vars[key].get().strip()
            if not v:
                raise ValueError(f"Please choose a value for '{key}'.")
            values[key] = v
        try:
            values["DaysSinceBaseline"] = int(float(self.vars["DaysSinceBaseline"].get()))
        except ValueError:
            raise ValueError("'Days since baseline' must be a number.")
        for col in VOLUME_COLS:
            try:
                x = float(self.vars[col].get().replace(",", ""))
            except ValueError:
                raise ValueError(f"'{col}' must be a number.")
            if x < 0:
                raise ValueError(f"'{col}' cannot be negative.")
            values[col] = x
        if values["Neurosensory"] < 1_000_000 or values["RPE"] < 100_000:
            raise ValueError("Neurosensory (>= 1,000,000) and RPE (>= 100,000) are far below any "
                             "real scan - this looks like a failed segmentation.")
        return values

    def on_predict(self):
        try:
            values = self.read_inputs()
        except ValueError as err:
            messagebox.showwarning("Check your input", str(err))
            return
        label, probs = predict_va(self.model, self.classes, values)
        self.result_label.config(text=f"Predicted VA group:  {CLASS_TEXT.get(label, label)}")
        for c, (bar, pct) in self.bars.items():
            bar["value"] = probs[c] * 100
            pct.config(text=f"{probs[c]:.1%}")


if __name__ == "__main__":
    App().mainloop()
