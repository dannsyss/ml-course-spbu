"""FastAPI-сервис для прогноза повторной госпитализации при диабете.

Модель предсказывает вероятность повторной госпитализации в течение 30 дней
по данным выписки. Все поля необязательны: если чего-то нет, imputer
подставит медиану или самое частое значение, а неизвестные категории
OneHotEncoder проигнорирует.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import DRUG_COLUMNS, make_features

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

app = FastAPI(
    title="Readmission risk classifier",
    description="Вероятность повторной госпитализации в течение 30 дней.",
    version="1.0.0",
)

model = joblib.load(ARTIFACTS / "model.joblib")
metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
THRESHOLD = float(metadata["threshold"])


class AdmissionFeatures(BaseModel):
    """Признаки одной госпитализации.

    Числовые поля — float, идентификаторы категорий — int (модель обучалась
    на целых кодах, строки «1» и число 1 для one-hot разные значения),
    текстовые категории — str.
    """

    # Числовые
    time_in_hospital: float | None = Field(default=None, ge=0, le=30)
    num_lab_procedures: float | None = Field(default=None, ge=0)
    num_procedures: float | None = Field(default=None, ge=0)
    num_medications: float | None = Field(default=None, ge=0)
    number_outpatient: float | None = Field(default=None, ge=0)
    number_emergency: float | None = Field(default=None, ge=0)
    number_inpatient: float | None = Field(default=None, ge=0)
    number_diagnoses: float | None = Field(default=None, ge=0)

    # Коды-категории
    admission_type_id: int | None = None
    discharge_disposition_id: int | None = None
    admission_source_id: int | None = None

    # Текстовые категории
    race: str | None = None
    gender: str | None = None
    age: str | None = Field(default=None, description='интервал вида "[70-80)"')
    weight: str | None = None
    payer_code: str | None = None
    medical_specialty: str | None = None
    max_glu_serum: str | None = None
    A1Cresult: str | None = None
    change: str | None = None
    diabetesMed: str | None = None
    diag_1: str | None = Field(default=None, description="код МКБ-9, например 250.83")
    diag_2: str | None = None
    diag_3: str | None = None

    # 21 препарат: No / Steady / Down / Up
    metformin: str | None = None
    repaglinide: str | None = None
    nateglinide: str | None = None
    chlorpropamide: str | None = None
    glimepiride: str | None = None
    acetohexamide: str | None = None
    glipizide: str | None = None
    glyburide: str | None = None
    tolbutamide: str | None = None
    pioglitazone: str | None = None
    rosiglitazone: str | None = None
    acarbose: str | None = None
    miglitol: str | None = None
    troglitazone: str | None = None
    tolazamide: str | None = None
    insulin: str | None = None
    glyburide_metformin: str | None = Field(default=None, alias="glyburide-metformin")
    glipizide_metformin: str | None = Field(default=None, alias="glipizide-metformin")
    glimepiride_pioglitazone: str | None = Field(
        default=None, alias="glimepiride-pioglitazone"
    )
    metformin_rosiglitazone: str | None = Field(
        default=None, alias="metformin-rosiglitazone"
    )
    metformin_pioglitazone: str | None = Field(
        default=None, alias="metformin-pioglitazone"
    )

    model_config = {"populate_by_name": True}


INPUT_COLUMNS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "race", "gender", "age", "weight", "payer_code", "medical_specialty",
    "max_glu_serum", "A1Cresult", "change", "diabetesMed",
    "diag_1", "diag_2", "diag_3",
] + DRUG_COLUMNS


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": metadata["model_name"]}


@app.post("/predict")
def predict(features: AdmissionFeatures) -> dict:
    payload = features.model_dump(by_alias=True)
    row = pd.DataFrame([{col: payload.get(col) for col in INPUT_COLUMNS}])

    X = make_features(row)

    probability = float(model.predict_proba(X)[0, 1])
    prediction = int(probability >= THRESHOLD)
    return {
        "probability": round(probability, 4),
        "prediction": prediction,
        "label": "readmitted <30d" if prediction else "not readmitted",
        "threshold": THRESHOLD,
    }
