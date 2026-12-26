"""Обучение, подбор порога и сохранение пайплайна.

Ключевые решения, которые отличают эту задачу от «просто классификации»:

1. **Валидация по пациентам.** 29.7% госпитализаций — повторные визиты тех же
   людей. Случайный KFold разнёс бы одного пациента по train и test, и модель
   фактически запоминала бы пациента. Поэтому GroupKFold по `patient_nbr`.

2. **Удаление утечки.** Пациенты, выписанные с кодом «умер» или «хоспис»,
   не могут быть госпитализированы повторно, поэтому у них почти всегда `NO`.
   Оставлять их — значит учить модель предсказывать смерть вместо реадмиссии.

3. **Порог по цене ошибок на обучающих данных.** Пропуск реадмиссии (FN)
   дороже лишнего наблюдения (FP) в 5 раз, поэтому порог подбирается по OOF,
   а не берётся 0.5.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .features import (
    ENGINEERED_CATEGORICAL,
    ENGINEERED_NUMERIC,
    GROUP_COLUMN,
    RANDOM_STATE,
    TARGET,
    add_features,
    drop_leaky_rows,
    load_raw_data,
    split_xy,
)

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

# Сколько стоит пропустить реадмиссию относительно лишнего наблюдения.
COST_FN = 5.0
COST_FP = 1.0

N_SPLITS = 5


def build_preprocessor() -> ColumnTransformer:
    """Числовые — медиана и масштаб, категориальные — мода и one-hot.

    Неизвестные категории на инференсе не ломают пайплайн:
    OneHotEncoder(handle_unknown="ignore") переводит их в нулевой вектор.
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, ENGINEERED_NUMERIC),
        ("cat", categorical, ENGINEERED_CATEGORICAL),
    ])


def candidate_models() -> dict[str, Pipeline]:
    """Четыре модели разной природы плюс одинаковый препроцессор."""
    return {
        "Логистическая регрессия": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=RANDOM_STATE)),
        ]),
        "Решающее дерево": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                             class_weight="balanced",
                                             random_state=RANDOM_STATE)),
        ]),
        "Случайный лес": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                             class_weight="balanced_subsample",
                                             n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
        "Гистограммный бустинг": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=400, max_leaf_nodes=31,
                l2_regularization=0.1, random_state=RANDOM_STATE,
            )),
        ]),
    }


def choose_threshold(y_true, proba, cost_fn: float = COST_FN, cost_fp: float = COST_FP):
    """Порог, минимизирующий суммарную стоимость ошибок.

    Стоимость = cost_fn × FN + cost_fp × FP. Считается по out-of-fold
    предсказаниям, то есть только на обучающих данных.
    """
    y_true = np.asarray(y_true)
    order = np.argsort(proba)
    proba_sorted = proba[order]
    y_sorted = y_true[order]

    total_positive = y_true.sum()
    tp = np.cumsum(y_sorted[::-1])[::-1]
    fp = np.cumsum((1 - y_sorted)[::-1])[::-1]
    fn = total_positive - tp
    costs = cost_fn * fn + cost_fp * fp

    best = int(np.argmin(costs))
    return float(proba_sorted[best]), {
        "cost": float(costs[best]),
        "fn": int(fn[best]),
        "fp": int(fp[best]),
    }


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    prediction = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
    }


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)

    raw = load_raw_data()
    raw = drop_leaky_rows(raw)
    featured = add_features(raw)
    X, y = split_xy(featured)
    groups = raw[GROUP_COLUMN].to_numpy()

    # Тест откладывается по пациентам: ни один пациент не попадает в обе части.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups[train_idx]

    print(f"госпитализаций: {len(X)} | обучение {len(X_train)} | тест {len(X_test)}")
    print(f"доля реадмиссии <30: {y.mean():.3f}")
    print(f"пациентов в тесте, пересекающихся с train: "
          f"{len(set(groups[test_idx]) & set(groups_train))}")

    cv = GroupKFold(n_splits=N_SPLITS)

    # --- Сравнение моделей ---
    cv_rows = []
    for name, model in candidate_models().items():
        result = cross_validate(
            model, X_train, y_train, groups=groups_train, cv=cv,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"},
            n_jobs=1,
        )
        cv_rows.append({
            "Модель": name,
            "PR-AUC": result["test_pr_auc"].mean(),
            "PR-AUC std": result["test_pr_auc"].std(),
            "ROC-AUC": result["test_roc_auc"].mean(),
            "F1": result["test_f1"].mean(),
        })
    cv_table = pd.DataFrame(cv_rows).sort_values("PR-AUC", ascending=False)
    print("\nСравнение моделей (GroupKFold по пациентам):")
    print(cv_table.round(4).to_string(index=False))

    # --- Настройка лучшей модели ---
    best_model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
    ])
    param_grid = {
        "model__learning_rate": [0.03, 0.05],
        "model__max_leaf_nodes": [31, 63],
        "model__l2_regularization": [0.0, 0.1],
    }
    search = GridSearchCV(best_model, param_grid, scoring="average_precision",
                          cv=cv, n_jobs=1)
    search.fit(X_train, y_train, groups=groups_train)
    best_model = search.best_estimator_
    print(f"\nЛучшие параметры: {search.best_params_}")
    print(f"PR-AUC на CV: {search.best_score_:.4f}")

    # --- Порог по OOF ---
    oof_proba = cross_val_predict(
        best_model, X_train, y_train, groups=groups_train, cv=cv,
        method="predict_proba", n_jobs=1,
    )[:, 1]
    threshold, threshold_info = choose_threshold(y_train, oof_proba)
    print(f"\nПорог по OOF: {threshold:.3f} "
          f"(FN={threshold_info['fn']}, FP={threshold_info['fp']}, "
          f"стоимость={threshold_info['cost']:.0f})")

    # --- Финальная оценка. Тест используется один раз ---
    best_model.fit(X_train, y_train)
    test_proba = best_model.predict_proba(X_test)[:, 1]
    test_metrics = classification_metrics(y_test, test_proba, threshold)
    print("\nФинальные метрики на отложенной выборке:")
    for metric, value in test_metrics.items():
        print(f"  {metric:18s} {value:.4f}")

    # --- Качество по подгруппам для карточки модели ---
    subgroup_rows = []
    for column, label in (("gender", "Пол"), ("race", "Раса"), ("age", "Возраст")):
        for value, idx in X_test.groupby(column, observed=True).groups.items():
            if len(idx) < 200:
                continue
            proba = test_proba[X_test.index.get_indexer(idx)]
            target = y_test.loc[idx]
            if target.nunique() < 2:
                continue
            subgroup_rows.append({
                "Группа": label,
                "Значение": str(value),
                "Объектов": len(idx),
                "Доля <30": float(target.mean()),
                "ROC-AUC": float(roc_auc_score(target, proba)),
                "PR-AUC": float(average_precision_score(target, proba)),
            })
    subgroups = pd.DataFrame(subgroup_rows).sort_values(["Группа", "Объектов"],
                                                        ascending=[True, False])
    print("\nКачество по подгруппам:")
    print(subgroups.round(3).to_string(index=False))

    # --- Сохранение ---
    joblib.dump(best_model, ARTIFACTS / "model.joblib")

    metadata = {
        "version": "1.0.0",
        "author": "Сысолятин Данила Николаевич, группа 26.М71-мм",
        "model_name": "hist_gradient_boosting",
        "threshold": threshold,
        "error_costs": {"false_negative": COST_FN, "false_positive": COST_FP},
        "target": "readmitted < 30 days",
        "positive_label": "<30",
        "random_state": RANDOM_STATE,
        "dataset": "UCI Diabetes 130-US hospitals (id=296)",
        "source": "ucimlrepo",
        "n_rows": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X.shape[1]),
        "positive_rate": float(y.mean()),
        "removed_expired_rows": int(len(load_raw_data()) - len(raw)),
        "cv": {
            "scheme": "GroupKFold",
            "n_splits": N_SPLITS,
            "group": GROUP_COLUMN,
            "note": "группировка по пациенту: 29.7% госпитализаций повторные",
        },
        "cv_results": cv_table.round(4).to_dict(orient="records"),
        "best_params": {k: v for k, v in search.best_params_.items()},
        "cv_pr_auc": float(search.best_score_),
        "test_metrics": test_metrics,
    }
    (ARTIFACTS / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    subgroups.round(4).to_csv(ARTIFACTS / "subgroups.csv", index=False)
    print(f"\nСохранено: {ARTIFACTS / 'model.joblib'}")
    print(f"Сохранено: {ARTIFACTS / 'metadata.json'}")
    print(f"Сохранено: {ARTIFACTS / 'subgroups.csv'}")


if __name__ == "__main__":
    main()
