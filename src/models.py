"""Classifiers and the held-out rejected applicants."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data import CATEGORICAL, FEATURES, NUMERIC, TARGET


def make_pipeline(model_name: str, seed: int) -> Pipeline:
    if model_name == "gradient_boosting":
        estimator = GradientBoostingClassifier(random_state=seed)
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=1,
        )
    else:
        raise ValueError(f"unknown model {model_name}")
    preprocess = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
        ]
    )
    return Pipeline([("prep", preprocess), ("clf", estimator)])


def fit_model(pipeline: Pipeline, train: pd.DataFrame) -> Pipeline:
    pipeline.fit(train.loc[:, FEATURES], train[TARGET])
    classes = [str(label) for label in pipeline.classes_]
    if classes != ["bad", "good"]:
        raise RuntimeError(f"expected class order ['bad', 'good'], got {classes}")
    return pipeline


def evaluate_model(pipeline: Pipeline, test: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    features = test.loc[:, FEATURES]
    labels = test[TARGET]
    predicted = pipeline.predict(features)
    probabilities = pipeline.predict_proba(features)
    good_index = list(pipeline.classes_).index("good")
    metrics = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "roc_auc_good": float(roc_auc_score((labels == "good").astype(int), probabilities[:, good_index])),
        "n_test": int(len(test)),
        "n_predicted_bad": int((predicted == "bad").sum()),
        "predicted_bad_rate": float((predicted == "bad").mean()),
    }
    rejected = test.loc[predicted == "bad"].copy()
    rejected["test_index"] = rejected.index.astype(int)
    return metrics, rejected.reset_index(drop=True)
