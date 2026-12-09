"""Counterfactual search under the shared actionability mask."""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.actionability import NumericRange, Range
from src.data import CATEGORICAL, FEATURES, NUMERIC, TARGET


def change_cost(
    original: pd.Series,
    counterfactual: pd.Series,
    mads: dict[str, float],
) -> float:
    cost = 0.0
    for feature in NUMERIC:
        cost += abs(float(counterfactual[feature]) - float(original[feature])) / mads[feature]
    for feature in CATEGORICAL:
        if str(counterfactual[feature]) != str(original[feature]):
            cost += 1.0
    return float(cost)


def sparsity_count(
    original: pd.Series,
    counterfactual: pd.Series,
    mads: dict[str, float],
    epsilon: float,
) -> int:
    changed = 0
    for feature in NUMERIC:
        scaled = abs(float(counterfactual[feature]) - float(original[feature])) / mads[feature]
        if scaled > epsilon:
            changed += 1
    for feature in CATEGORICAL:
        if str(counterfactual[feature]) != str(original[feature]):
            changed += 1
    return int(changed)


def selection_score(cost: float, sparsity: int, proximity_weight: float, sparsity_weight: float) -> float:
    return proximity_weight * cost + sparsity_weight * float(sparsity)


def project_to_permitted(
    original: pd.Series,
    counterfactual: pd.Series,
    features_to_vary: list[str],
    permitted: dict[str, Range],
) -> pd.Series:
    projected = original.loc[FEATURES].copy()
    vary = set(features_to_vary)
    for feature in vary:
        allowed = permitted[feature]
        if isinstance(allowed, NumericRange):
            value = float(counterfactual[feature])
            projected[feature] = float(min(max(value, allowed.low), allowed.high))
        else:
            value = str(counterfactual[feature])
            projected[feature] = value if value in set(allowed.levels) else str(original[feature])
    return projected


def _row_frame(row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([{feature: row[feature] for feature in FEATURES}])


def _predict_label(model, row: pd.Series) -> str:
    return str(model.predict(_row_frame(row))[0])


@dataclass
class SearchResult:
    counterfactual: pd.Series | None
    score: float | None


class MatchedRandomSearch:
    """One sampler and one cost for every experimental condition."""

    def __init__(
        self,
        model,
        mads: dict[str, float],
        n_samples: int,
        proximity_weight: float,
        sparsity_weight: float,
        sparsity_epsilon: float,
    ):
        self.model = model
        self.mads = mads
        self.n_samples = n_samples
        self.proximity_weight = proximity_weight
        self.sparsity_weight = sparsity_weight
        self.sparsity_epsilon = sparsity_epsilon
        self.name = "matched_random"

    def search(
        self,
        original: pd.Series,
        features_to_vary: list[str],
        permitted: dict[str, Range],
        seed: int,
    ) -> SearchResult:
        if not features_to_vary:
            return SearchResult(None, None)
        candidates = _candidate_frame(original, features_to_vary, permitted, self.n_samples, seed)
        predicted = np.asarray(self.model.predict(candidates)).astype(str)
        good = predicted == "good"
        if not np.any(good):
            return SearchResult(None, None)
        best_row = None
        best_key = None
        for index in np.flatnonzero(good):
            row = candidates.iloc[int(index)]
            cost = change_cost(original, row, self.mads)
            sparsity = sparsity_count(original, row, self.mads, self.sparsity_epsilon)
            score = selection_score(cost, sparsity, self.proximity_weight, self.sparsity_weight)
            key = (score, cost)
            if best_key is None or key < best_key:
                best_key = key
                best_row = row
        return SearchResult(best_row.loc[FEATURES], float(best_key[0]))


def _candidate_frame(
    original: pd.Series,
    features_to_vary: list[str],
    permitted: dict[str, Range],
    n_samples: int,
    seed: int,
) -> pd.DataFrame:
    systematic = [_row_frame(original).iloc[0]]
    for feature in features_to_vary:
        allowed = permitted[feature]
        if isinstance(allowed, NumericRange):
            if not allowed.has_slack:
                continue
            for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                row = original.loc[FEATURES].copy()
                row[feature] = allowed.low + fraction * (allowed.high - allowed.low)
                systematic.append(row)
        else:
            for level in allowed.levels:
                row = original.loc[FEATURES].copy()
                row[feature] = level
                systematic.append(row)
    base = _repeat_row(original, n_samples)
    rng = np.random.default_rng(seed)
    width = len(features_to_vary)
    mask = rng.integers(0, 2, size=(n_samples, width))
    empty = mask.sum(axis=1) == 0
    if np.any(empty):
        mask[empty, rng.integers(0, width, size=int(empty.sum()))] = 1
    for column, feature in enumerate(features_to_vary):
        allowed = permitted[feature]
        use = mask[:, column].astype(bool)
        if isinstance(allowed, NumericRange):
            values = np.full(n_samples, float(original[feature]))
            if allowed.has_slack:
                values[use] = rng.uniform(allowed.low, allowed.high, size=int(use.sum()))
            base[feature] = values
        else:
            values = np.full(n_samples, str(original[feature]), dtype=object)
            if allowed.has_slack:
                drawn = rng.choice(list(allowed.levels), size=int(use.sum()))
                values[use] = drawn
            base[feature] = values
    systematic_frame = pd.DataFrame(systematic)
    frame = pd.concat([systematic_frame, base], ignore_index=True).loc[:, FEATURES]
    for feature in NUMERIC:
        frame[feature] = frame[feature].astype(float)
    for feature in CATEGORICAL:
        frame[feature] = frame[feature].astype(str)
    return frame


def _repeat_row(original: pd.Series, n_samples: int) -> pd.DataFrame:
    columns = {}
    for feature in FEATURES:
        if feature in NUMERIC:
            columns[feature] = np.full(n_samples, float(original[feature]), dtype=float)
        else:
            columns[feature] = np.full(n_samples, str(original[feature]), dtype=object)
    return pd.DataFrame(columns)


class DiceSearch:
    """DiCE random search with per-person permitted ranges.

    dice-ml 0.12 ignores proximity_weight and sparsity_weight for method='random'.
    Those weights are applied here by keeping the lowest-scoring counterfactual
    from the pool DiCE returns. Every condition uses the same sample budget.
    """

    def __init__(
        self,
        train: pd.DataFrame,
        model,
        mads: dict[str, float],
        sample_size: int,
        pool_size: int,
        proximity_weight: float,
        sparsity_weight: float,
        sparsity_epsilon: float,
    ):
        import os

        os.environ["TQDM_DISABLE"] = "1"
        import dice_ml

        dataset = train.loc[:, FEATURES + [TARGET]].copy()
        self.data = dice_ml.Data(
            dataframe=dataset,
            continuous_features=list(NUMERIC),
            outcome_name=TARGET,
        )
        self.model_interface = dice_ml.Model(model=model, backend="sklearn")
        self.explainer = dice_ml.Dice(self.data, self.model_interface, method="random")
        self.model = model
        self.mads = mads
        self.sample_size = sample_size
        self.pool_size = pool_size
        self.proximity_weight = proximity_weight
        self.sparsity_weight = sparsity_weight
        self.sparsity_epsilon = sparsity_epsilon
        self.name = "dice_random"

    def search(
        self,
        original: pd.Series,
        features_to_vary: list[str],
        permitted: dict[str, Range],
        seed: int,
    ) -> SearchResult:
        if not features_to_vary:
            return SearchResult(None, None)
        query = _row_frame(original)
        permitted_range = {}
        for feature in features_to_vary:
            allowed = permitted[feature]
            if isinstance(allowed, NumericRange):
                permitted_range[feature] = [float(allowed.low), float(allowed.high)]
            else:
                permitted_range[feature] = [str(level) for level in allowed.levels]
        np.random.seed(seed)
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                result = self.explainer.generate_counterfactuals(
                    query,
                    total_CFs=self.pool_size,
                    desired_class="opposite",
                    features_to_vary=list(features_to_vary),
                    permitted_range=permitted_range,
                    random_seed=int(seed),
                    sample_size=self.sample_size,
                    posthoc_sparsity_param=0.0,
                    verbose=False,
                )
        except Exception as exc:
            if "No counterfactuals found" not in str(exc):
                raise
            return SearchResult(None, None)
        example = result.cf_examples_list[0]
        found = example.final_cfs_df_sparse
        if found is None or len(found) == 0:
            found = example.final_cfs_df
        if found is None or len(found) == 0:
            return SearchResult(None, None)
        best_row = None
        best_score = None
        best_cost = None
        for _, candidate in found.iterrows():
            projected = project_to_permitted(original, candidate, features_to_vary, permitted)
            if _predict_label(self.model, projected) != "good":
                continue
            cost = change_cost(original, projected, self.mads)
            sparsity = sparsity_count(original, projected, self.mads, self.sparsity_epsilon)
            score = selection_score(cost, sparsity, self.proximity_weight, self.sparsity_weight)
            if best_score is None or score < best_score or (score == best_score and cost < best_cost):
                best_row = projected
                best_score = score
                best_cost = cost
        return SearchResult(best_row, None if best_score is None else float(best_score))
