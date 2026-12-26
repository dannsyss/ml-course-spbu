"""Общая подготовка данных и конструирование признаков.

Модуль импортируется и ноутбуком, и сервисом, чтобы признаки при обучении
и в продакшене считались одинаково.

Данные: UCI «Diabetes 130-US hospitals for years 1999-2008» (id=296).
Госпитализации пациентов с диабетом, цель — повторная госпитализация
в течение 30 дней.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RANDOM_STATE = 42

TARGET = "readmitted"
POSITIVE_LABEL = "<30"

# Идентификаторы. encounter_id — номер госпитализации, patient_nbr — пациент.
# patient_nbr нужен как группа при валидации: один пациент может встречаться
# в данных несколько раз, и случайный KFold разнёс бы его по train и test.
ID_COLUMNS = ["encounter_id", "patient_nbr"]
GROUP_COLUMN = "patient_nbr"

# Коды выписки, при которых повторная госпитализация невозможна:
# 11 — умер, 13/14 — хоспис, 19/20/21 — умер/хоспис (дома или в стационаре).
# Такие строки удаляются: цель у них определена не клинически, а фактом смерти.
EXPIRED_DISPOSITION_IDS = [11, 13, 14, 19, 20, 21]

# Лекарства, которые в данных принимает ровно один пациент: информации нет.
CONSTANT_COLUMNS = ["examide", "citoglipton"]

NUMERIC_FEATURES = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

# 21 колонка с лекарствами: значения No / Steady / Down / Up.
DRUG_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

DIAG_COLUMNS = ["diag_1", "diag_2", "diag_3"]

CATEGORICAL_FEATURES = [
    "race", "gender", "age", "weight",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "payer_code", "medical_specialty",
    "max_glu_serum", "A1Cresult",
    "change", "diabetesMed",
] + DRUG_COLUMNS

# Главы МКБ-9. Нужны, чтобы свернуть 700+ кодов диагнозов до осмысленных групп:
# в сыром виде почти каждый код встречается редко, и модель не может их выучить.
ICD9_CHAPTERS = [
    (1, 139, "инфекции"),
    (140, 239, "новообразования"),
    (240, 279, "эндокринные"),
    (280, 289, "кровь"),
    (290, 319, "психические"),
    (320, 359, "нервная система"),
    (360, 389, "органы чувств"),
    (390, 459, "кровообращение"),
    (460, 519, "дыхание"),
    (520, 579, "пищеварение"),
    (580, 629, "мочеполовая"),
    (630, 679, "беременность"),
    (680, 709, "кожа"),
    (710, 739, "опорно-двигательная"),
    (740, 759, "врождённые"),
    (760, 779, "перинатальные"),
    (780, 799, "симптомы"),
    (800, 999, "травмы"),
]


def load_raw_data() -> pd.DataFrame:
    """Загружает датасет из UCI и приводит цель к бинарному виду.

    ucimlrepo отдаёт признаки, идентификаторы и цель отдельными блоками,
    поэтому они склеиваются обратно в одну таблицу.
    """
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=296)
    parts = [dataset.data.features, dataset.data.targets]
    if dataset.data.ids is not None:
        parts = [dataset.data.ids] + parts
    df = pd.concat(parts, axis=1).copy()

    df[TARGET] = df[TARGET].astype("string").str.strip()
    return df


def icd9_chapter(code) -> str:
    """Сворачивает код МКБ-9 до главы.

    Коды вида «250.83», «V57», «E849». Диабет (250) выделяется отдельно:
    это профильное заболевание выборки, и он чаще других связан с реадмиссией.
    """
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "нет диагноза"

    text = str(code).strip()
    if not text or text.lower() in {"nan", "none"}:
        return "нет диагноза"
    if text.startswith("V"):
        return "доп. факторы"
    if text.startswith("E"):
        return "внешние причины"

    try:
        value = float(text)
    except ValueError:
        return "прочее"

    if 250 <= value < 251:
        return "диабет"
    for low, high, name in ICD9_CHAPTERS:
        if low <= value <= high:
            return name
    return "прочее"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет производные признаки. Не меняет исходный DataFrame."""
    result = df.copy()

    # Сервис может прислать None или строки — приводим к числам.
    for col in NUMERIC_FEATURES:
        if col in result:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    # Возраст в данных — интервал, для моделей полезнее середина интервала.
    if "age" in result:
        result["age_mid"] = (
            result["age"].astype("string")
            .str.extract(r"\[(\d+)-")[0]
            .astype(float) + 5
        )

    # Предыдущая нагрузка на систему здравоохранения — сильнейший предиктор.
    if {"number_outpatient", "number_emergency", "number_inpatient"} <= set(result):
        result["total_prior_visits"] = (
            result["number_outpatient"].fillna(0)
            + result["number_emergency"].fillna(0)
            + result["number_inpatient"].fillna(0)
        )
        result["had_prior_inpatient"] = (result["number_inpatient"].fillna(0) > 0).astype(int)

    # Интенсивность лечения в день госпитализации.
    if "time_in_hospital" in result:
        days = result["time_in_hospital"].clip(lower=1)
        for col, name in (
            ("num_medications", "meds_per_day"),
            ("num_lab_procedures", "labs_per_day"),
            ("num_procedures", "procedures_per_day"),
        ):
            if col in result:
                result[name] = result[col] / days

    # Сколько препаратов пациент реально принимает.
    present = [c for c in DRUG_COLUMNS if c in result]
    if present:
        result["n_active_drugs"] = (
            result[present].astype("string").ne("No").sum(axis=1)
        )

    # Диагнозы: 700+ уникальных кодов сворачиваются до глав МКБ-9.
    for col in DIAG_COLUMNS:
        if col in result:
            result[f"{col}_chapter"] = result[col].map(icd9_chapter)

    if {"diag_1_chapter", "diag_2_chapter"} <= set(result):
        result["diag_1_eq_2"] = (
            result["diag_1_chapter"] == result["diag_2_chapter"]
        ).astype(int)

    # Число пропусков в строке: сам факт отсутствия анализов информативен.
    result["n_missing"] = result.isna().sum(axis=1)

    return result


ENGINEERED_NUMERIC = NUMERIC_FEATURES + [
    "age_mid",
    "total_prior_visits",
    "had_prior_inpatient",
    "meds_per_day",
    "labs_per_day",
    "procedures_per_day",
    "n_active_drugs",
    "diag_1_eq_2",
    "n_missing",
]

ENGINEERED_CATEGORICAL = CATEGORICAL_FEATURES + [
    "diag_1_chapter",
    "diag_2_chapter",
    "diag_3_chapter",
]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Матрица признаков без целевой переменной.

    Нужна сервису: на инференсе цели нет, а признаки должны собираться
    ровно так же, как при обучении.
    """
    featured = add_features(df)
    return featured[ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL].copy()


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Возвращает матрицу признаков и бинарную цель (1 = реадмиссия <30 дней)."""
    X = make_features(df)
    y = (df[TARGET] == POSITIVE_LABEL).astype(int)
    return X, y


def drop_leaky_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Убирает строки, где цель определена не клинически.

    Умершие и пациенты хосписа не могут быть госпитализированы повторно,
    поэтому у них почти всегда `NO`. Оставлять их — значит учить модель
    предсказывать смерть вместо реадмиссии.
    """
    if "discharge_disposition_id" not in df:
        return df
    mask = ~pd.to_numeric(df["discharge_disposition_id"], errors="coerce").isin(
        EXPIRED_DISPOSITION_IDS
    )
    return df.loc[mask].reset_index(drop=True)
