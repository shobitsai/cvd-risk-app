"""The 11 values the doctor provides, plus validation rules shared by every input method."""
from typing import Annotated

from pydantic import BaseModel, Field, model_validator

FEATURE_ORDER = [
    "age_years", "gender", "height", "weight", "bmi", "ap_hi", "ap_lo",
    "pulse_pressure", "cholesterol", "gluc", "smoke", "alco", "active",
]
INPUT_FIELDS = ["age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
                "cholesterol", "gluc", "smoke", "alco", "active"]
RANGES = {
    "age_years": (18, 100), "gender": (1, 2), "height": (100, 220), "weight": (30, 250),
    "ap_hi": (80, 250), "ap_lo": (40, 200), "cholesterol": (1, 3), "gluc": (1, 3),
    "smoke": (0, 1), "alco": (0, 1), "active": (0, 1),
}
CATEGORICAL = {"gender", "cholesterol", "gluc", "smoke", "alco", "active"}
LABELS = {
    "age_years": "Age", "gender": "Sex", "height": "Height", "weight": "Weight", "bmi": "BMI",
    "ap_hi": "Systolic blood pressure", "ap_lo": "Diastolic blood pressure",
    "pulse_pressure": "Pulse pressure", "cholesterol": "Cholesterol", "gluc": "Glucose",
    "smoke": "Smoking", "alco": "Alcohol", "active": "Physical activity",
}
LEVELS = {1: "normal", 2: "above normal", 3: "well above normal"}


def display(field: str, v: float) -> str:
    if field == "gender":
        return "male" if v == 2 else "female"
    if field in ("cholesterol", "gluc"):
        return LEVELS[int(v)]
    if field in ("smoke", "alco", "active"):
        return "yes" if v else "no"
    unit = {"age_years": " years", "height": " cm", "weight": " kg", "ap_hi": " mmHg",
            "ap_lo": " mmHg", "pulse_pressure": " mmHg"}.get(field, "")
    return f"{v:.1f}".rstrip("0").rstrip(".") + unit


def in_range(field: str, v) -> bool:
    lo, hi = RANGES[field]
    return lo <= v <= hi and (field not in CATEGORICAL or float(v).is_integer())


class PatientInput(BaseModel):
    """Every value is required. Nothing is ever filled in silently."""
    age_years: Annotated[float, Field(ge=18, le=100)]
    gender: Annotated[int, Field(ge=1, le=2)]
    height: Annotated[float, Field(ge=100, le=220)]
    weight: Annotated[float, Field(ge=30, le=250)]
    ap_hi: Annotated[float, Field(ge=80, le=250)]
    ap_lo: Annotated[float, Field(ge=40, le=200)]
    cholesterol: Annotated[int, Field(ge=1, le=3)]
    gluc: Annotated[int, Field(ge=1, le=3)]
    smoke: Annotated[int, Field(ge=0, le=1)]
    alco: Annotated[int, Field(ge=0, le=1)]
    active: Annotated[int, Field(ge=0, le=1)]

    @model_validator(mode="after")
    def bp_order(self):
        if self.ap_lo >= self.ap_hi:
            raise ValueError("Diastolic blood pressure must be lower than systolic.")
        return self

    def features(self) -> dict:
        d = self.model_dump()
        d["bmi"] = d["weight"] / (d["height"] / 100) ** 2
        d["pulse_pressure"] = d["ap_hi"] - d["ap_lo"]
        return {k: float(d[k]) for k in FEATURE_ORDER}
