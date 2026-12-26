"""Общие фикстуры: пути к проекту и минимальный набор данных.

Тесты не скачивают датасет из сети: используется маленькая таблица с той же
схемой колонок. Так проверка пайплайна занимает секунды и работает офлайн.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DIAG_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
)


def _row(**overrides) -> dict:
    """Одна госпитализация со всеми обязательными колонками."""
    row = {col: 1.0 for col in NUMERIC_FEATURES}
    row.update({
        "race": "Caucasian",
        "gender": "Female",
        "age": "[70-80)",
        "weight": None,
        "admission_type_id": 1,
        "discharge_disposition_id": 1,
        "admission_source_id": 7,
        "payer_code": "MC",
        "medical_specialty": "InternalMedicine",
        "max_glu_serum": None,
        "A1Cresult": None,
        "change": "No",
        "diabetesMed": "Yes",
    })
    for col in CATEGORICAL_FEATURES:
        row.setdefault(col, "No")
    row.update({"diag_1": "250.83", "diag_2": "428", "diag_3": "401"})
    row[TARGET] = "NO"
    row.update(overrides)
    return row


@pytest.fixture()
def raw_frame() -> pd.DataFrame:
    """Четыре госпитализации: разные пациенты, годы и коды выписки."""
    rows = [
        _row(**{TARGET: "NO"}),
        _row(**{TARGET: "<30", "number_inpatient": 3.0, "discharge_disposition_id": 3}),
        _row(**{TARGET: ">30", "age": "[50-60)", "diag_1": "428"}),
        # умер в стационаре — должен отфильтроваться как утечка
        _row(**{TARGET: "NO", "discharge_disposition_id": 11}),
    ]
    frame = pd.DataFrame(rows)
    frame["encounter_id"] = [1, 2, 3, 4]
    frame["patient_nbr"] = [10, 11, 12, 13]
    return frame
