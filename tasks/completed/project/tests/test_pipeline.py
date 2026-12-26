"""Тесты пайплайна: признаки, цель, фильтр утечки, загрузка модели."""

from __future__ import annotations

import numpy as np

from src.features import (
    ENGINEERED_CATEGORICAL,
    ENGINEERED_NUMERIC,
    TARGET,
    drop_leaky_rows,
    icd9_chapter,
    make_features,
    split_xy,
)


def test_make_features_returns_all_columns(raw_frame):
    X = make_features(raw_frame)

    assert list(X.columns) == ENGINEERED_NUMERIC + ENGINEERED_CATEGORICAL
    assert len(X) == len(raw_frame)
    assert X.shape[1] == 54


def test_prior_visits_are_summed(raw_frame):
    raw_frame.loc[0, ["number_outpatient", "number_emergency", "number_inpatient"]] = [2, 3, 4]
    X = make_features(raw_frame)

    assert X.loc[0, "total_prior_visits"] == 9
    assert X.loc[0, "had_prior_inpatient"] == 1


def test_age_midpoint_from_interval(raw_frame):
    X = make_features(raw_frame)

    assert X.loc[0, "age_mid"] == 75  # [70-80) -> 70 + 5


def test_icd9_chapter_mapping():
    assert icd9_chapter("250.83") == "диабет"
    assert icd9_chapter("428") == "кровообращение"
    assert icd9_chapter("486") == "дыхание"
    assert icd9_chapter("V57") == "доп. факторы"
    assert icd9_chapter("E849") == "внешние причины"
    assert icd9_chapter(np.nan) == "нет диагноза"
    assert icd9_chapter(None) == "нет диагноза"


def test_target_binarization(raw_frame):
    X, y = split_xy(raw_frame)

    assert list(y) == [0, 1, 0, 0]
    assert y.dtype == int
    assert TARGET not in X.columns


def test_expired_patients_are_dropped(raw_frame):
    cleaned = drop_leaky_rows(raw_frame)

    assert len(cleaned) == 3
    assert 11 not in cleaned["discharge_disposition_id"].tolist()


def test_model_loads_and_predicts(raw_frame):
    import joblib

    from tests.conftest import PROJECT_ROOT

    model = joblib.load(PROJECT_ROOT / "artifacts" / "model.joblib")
    X = make_features(drop_leaky_rows(raw_frame))

    proba = model.predict_proba(X)
    assert proba.shape == (3, 2)
    assert np.all(proba >= 0) and np.all(proba <= 1)
    assert np.allclose(proba.sum(axis=1), 1.0)
