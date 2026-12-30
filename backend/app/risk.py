"""Loads the trained model and turns one patient into a score, explanation and warnings.

The model is five XGBoost models, each with its own sigmoid calibration; the score is their average.
Medical rules were built in during training: the score cannot fall when blood pressure, age, weight,
cholesterol, glucose, smoking or alcohol get worse, or when activity stops.

To swap in a retrained model, replace the files in backend/models with the "app_model" folder
that the research notebook produces, then restart.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .fields import FEATURE_ORDER, LABELS, PatientInput, display

MODEL_DIR = Path(os.environ.get("CVD_MODEL_DIR") or Path(__file__).parent.parent / "models")

# The training data does not show the known harm of these, so the model gives them almost no weight.
# They are never presented as reasons, and a patient who has them gets a warning instead.
UNRELIABLE = {
    "smoke": "The training data does not show the known harm of smoking, so it barely changes the score.",
    "alco": "The training data does not show the known harm of alcohol, so it barely changes the score.",
    "gluc": "Once cholesterol and blood pressure are known, the training data shows little effect of glucose, so it barely changes the score.",
}
UNDERSTATED = {"smoke": (1, "This patient smokes"), "alco": (1, "This patient drinks alcohol"),
               "gluc": (2, "This patient has raised glucose")}
SIMULATABLE = ["ap_hi", "ap_lo", "weight", "cholesterol", "active"]


class RiskModel:
    def __init__(self):
        meta = json.loads((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
        if meta["features"] != FEATURE_ORDER:
            raise ValueError("backend/models was trained with different features than this app uses.")
        self.threshold = meta["threshold"]
        self.calibration = meta["calibration"]
        # Smallest and largest split points the trees learned. Outside these the score stops changing.
        self.learned = meta["learned_range"]
        self.boosters = [xgb.Booster(model_file=MODEL_DIR / f"fold_{i}.ubj") for i in range(len(self.calibration))]

    def score(self, rows: list[dict]) -> np.ndarray:
        x = xgb.DMatrix(pd.DataFrame(rows)[FEATURE_ORDER])
        return np.mean([1 / (1 + np.exp(a * b.predict(x).astype(float) + c))
                        for b, (a, c) in zip(self.boosters, self.calibration)], axis=0)

    def contributions(self, features: dict) -> np.ndarray:
        """TreeSHAP averaged over the five models whose average is the displayed score."""
        x = xgb.DMatrix(pd.DataFrame([features])[FEATURE_ORDER])
        return np.mean([b.predict(x, pred_contribs=True)[0][:-1] for b in self.boosters], axis=0)

    def assess(self, patient: PatientInput) -> dict:
        f = patient.features()
        contribs = self.contributions(f)
        total = float(np.abs(contribs).sum()) or 1.0
        factors = [{
            "feature": name, "label": LABELS[name], "value": f[name], "display": display(name, f[name]),
            "contribution": float(c), "share": abs(float(c)) / total,
            "direction": "raises" if c > 0 else "lowers",
            "reliable": name not in UNRELIABLE, "note": UNRELIABLE.get(name),
        } for name, c in zip(FEATURE_ORDER, contribs)]
        factors.sort(key=lambda r: -abs(r["contribution"]))
        p = float(self.score([f])[0])
        return {"probability": p, "threshold": self.threshold, "above_threshold": p >= self.threshold,
                "bmi": f["bmi"], "pulse_pressure": f["pulse_pressure"],
                "factors": factors, "warnings": self.warnings(f)}

    def warnings(self, f: dict) -> list[dict]:
        out = [{"field": name, "label": LABELS[name],
                "text": f"{who}, but the model gives this almost no weight. The true risk may be higher than the score."}
               for name, (level, who) in UNDERSTATED.items() if f[name] >= level]
        for name, (lo, hi) in self.learned.items():
            if lo <= f[name] <= hi:
                continue
            side = "below" if f[name] < lo else "above"
            text = (f"{LABELS[name]} {display(name, f[name])} is {side} the range the model learned from "
                    f"({lo} to {hi}). It treats this patient like someone at the edge of that range, "
                    "so rely on clinical judgement.")
            out.append({"field": name, "label": LABELS[name], "text": text})
        return out

    def simulate(self, patient: PatientInput, changes: dict) -> dict:
        changed = PatientInput(**{**patient.model_dump(), **changes})
        before, after = self.score([patient.features(), changed.features()])
        return {"before": float(before), "after": float(after), "warnings": self.warnings(changed.features())}
