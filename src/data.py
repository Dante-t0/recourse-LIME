"""German Credit loading and the shared feature schema."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

TARGET = "class"
FEATURES = [
    "checking_status",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_commitment",
    "personal_status",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
]
NUMERIC = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]
CATEGORICAL = [name for name in FEATURES if name not in NUMERIC]


def load_credit_g() -> pd.DataFrame:
    bunch = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    frame = bunch.frame.loc[:, FEATURES + [TARGET]].copy()
    for name in CATEGORICAL + [TARGET]:
        frame[name] = frame[name].astype(str)
    for name in NUMERIC:
        frame[name] = frame[name].astype(float)
    return frame.reset_index(drop=True)


def split_frame(frame: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=frame[TARGET],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def category_levels(frame: pd.DataFrame) -> dict[str, list[str]]:
    return {name: sorted(frame[name].astype(str).unique().tolist()) for name in CATEGORICAL}


def encode_frame(
    frame: pd.DataFrame,
    levels: dict[str, list[str]],
) -> np.ndarray:
    encoded = np.zeros((len(frame), len(FEATURES)), dtype=float)
    for index, name in enumerate(FEATURES):
        if name in CATEGORICAL:
            mapping = {value: code for code, value in enumerate(levels[name])}
            encoded[:, index] = frame[name].astype(str).map(mapping).astype(float).to_numpy()
        else:
            encoded[:, index] = frame[name].astype(float).to_numpy()
    return encoded


def numpy_to_frame(values: np.ndarray, levels: dict[str, list[str]]) -> pd.DataFrame:
    values = np.atleast_2d(np.asarray(values, dtype=float))
    columns: dict[str, object] = {}
    for index, name in enumerate(FEATURES):
        if name in CATEGORICAL:
            choices = levels[name]
            codes = np.rint(values[:, index]).astype(int)
            codes = np.clip(codes, 0, len(choices) - 1)
            columns[name] = [choices[code] for code in codes]
        else:
            columns[name] = values[:, index]
    return pd.DataFrame(columns)[FEATURES]
