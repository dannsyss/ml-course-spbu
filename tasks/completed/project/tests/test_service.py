"""Тесты сервиса: полный запрос, пустой запрос, неизвестные категории.

Эндпоинты вызываются как обычные функции: TestClient требует httpx,
а проверяемая логика — это сборка признаков и предикт, а не транспорт.
"""

from __future__ import annotations

import json

from service import AdmissionFeatures, predict

from tests.conftest import PROJECT_ROOT

FULL_ROW = {
    "time_in_hospital": 5,
    "num_lab_procedures": 45,
    "num_procedures": 1,
    "num_medications": 15,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 2,
    "number_diagnoses": 9,
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "admission_source_id": 7,
    "race": "Caucasian",
    "gender": "Female",
    "age": "[70-80)",
    "weight": "[75-100)",
    "payer_code": "MC",
    "medical_specialty": "InternalMedicine",
    "max_glu_serum": "Norm",
    "A1Cresult": ">7",
    "change": "Ch",
    "diabetesMed": "Yes",
    "diag_1": "250.83",
    "diag_2": "428",
    "diag_3": "401",
    "insulin": "Up",
    "metformin": "Steady",
}


def test_predict_returns_expected_keys():
    result = predict(AdmissionFeatures(**FULL_ROW))

    assert set(result) == {"probability", "prediction", "label", "threshold"}
    assert 0.0 <= result["probability"] <= 1.0
    assert result["prediction"] in (0, 1)
    assert result["label"] in {"readmitted <30d", "not readmitted"}


def test_predict_uses_threshold_from_metadata():
    metadata = json.loads((PROJECT_ROOT / "artifacts" / "metadata.json").read_text("utf-8"))
    result = predict(AdmissionFeatures(**FULL_ROW))

    assert result["threshold"] == metadata["threshold"]
    assert result["prediction"] == int(result["probability"] >= metadata["threshold"])


def test_empty_request_does_not_fail():
    result = predict(AdmissionFeatures())

    assert 0.0 <= result["probability"] <= 1.0


def test_unknown_categories_do_not_fail():
    result = predict(AdmissionFeatures(
        race="Atlantis", diag_1="ZZZ", medical_specialty="Wizardry", age="[200-300)"
    ))

    assert 0.0 <= result["probability"] <= 1.0


def test_missing_numeric_fields_do_not_fail():
    result = predict(AdmissionFeatures(age="[60-70)", number_inpatient=None))

    assert 0.0 <= result["probability"] <= 1.0
