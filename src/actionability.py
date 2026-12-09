"""Frozen actionability mask for German Credit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yaml

from src.data import CATEGORICAL, FEATURES, NUMERIC


@dataclass(frozen=True)
class NumericRange:
    low: float
    high: float

    @property
    def has_slack(self) -> bool:
        return (self.high - self.low) > 1e-8


@dataclass(frozen=True)
class CategoricalRange:
    levels: tuple[str, ...]

    @property
    def has_slack(self) -> bool:
        return len(set(self.levels)) > 1


Range = NumericRange | CategoricalRange


class Actionability:
    def __init__(self, raw: dict):
        self.immutable = [str(name) for name in raw["immutable"]]
        self.ordered = {
            str(name): {
                "ladder": [str(level) for level in spec["ladder"]],
                "off_ladder": [str(level) for level in spec.get("off_ladder", [])],
            }
            for name, spec in raw["ordered_increase"].items()
        }
        self.decrease_numeric = [str(name) for name in raw["decrease_numeric"]]
        self.directional = {
            str(name): {
                "only_from": str(spec["only_from"]),
                "only_to": str(spec["only_to"]),
                "levels": [str(level) for level in spec["levels"]],
            }
            for name, spec in raw["directional_categorical"].items()
        }
        self.unordered = {
            str(name): [str(level) for level in spec["levels"]]
            for name, spec in raw["unordered_categorical"].items()
        }
        self._validate_partition(FEATURES)

    def actionable_features(self) -> list[str]:
        names = (
            list(self.ordered)
            + list(self.decrease_numeric)
            + list(self.directional)
            + list(self.unordered)
        )
        return names

    def is_actionable(self, feature: str) -> bool:
        return feature in set(self.actionable_features())

    def permitted(self, feature: str, current, train_mins: dict[str, float]) -> Range:
        if feature in self.decrease_numeric:
            current_value = float(current)
            floor = float(train_mins[feature])
            if current_value <= floor + 1e-8:
                return NumericRange(current_value, current_value)
            return NumericRange(floor, current_value)
        if feature in self.ordered:
            spec = self.ordered[feature]
            current_value = str(current)
            if current_value in spec["off_ladder"]:
                return CategoricalRange((current_value,))
            ladder = spec["ladder"]
            index = ladder.index(current_value)
            return CategoricalRange(tuple(ladder[index:]))
        if feature in self.directional:
            spec = self.directional[feature]
            current_value = str(current)
            if current_value == spec["only_from"]:
                return CategoricalRange((spec["only_from"], spec["only_to"]))
            return CategoricalRange((current_value,))
        if feature in self.unordered:
            return CategoricalRange(tuple(self.unordered[feature]))
        raise KeyError(feature)

    def has_slack(self, feature: str, current, train_mins: dict[str, float]) -> bool:
        return self.permitted(feature, current, train_mins).has_slack

    def permitted_map(
        self,
        row: pd.Series,
        features: list[str],
        train_mins: dict[str, float],
    ) -> dict[str, Range]:
        return {feature: self.permitted(feature, row[feature], train_mins) for feature in features}

    def violations(
        self,
        original: pd.Series,
        counterfactual: pd.Series,
        features_to_vary: list[str],
        train_mins: dict[str, float],
    ) -> list[str]:
        vary = set(features_to_vary)
        problems: list[str] = []
        for feature in FEATURES:
            if feature in self.immutable and not _same(original[feature], counterfactual[feature], feature):
                problems.append(f"immutable {feature} changed")
            if feature not in vary and not _same(original[feature], counterfactual[feature], feature):
                problems.append(f"frozen {feature} changed")
        for feature in vary:
            if feature in self.immutable:
                problems.append(f"{feature} is immutable but listed to vary")
                continue
            allowed = self.permitted(feature, original[feature], train_mins)
            value = counterfactual[feature]
            if isinstance(allowed, NumericRange):
                numeric = float(value)
                if numeric < allowed.low - 1e-4 or numeric > allowed.high + 1e-4:
                    problems.append(f"{feature}={numeric} outside [{allowed.low}, {allowed.high}]")
            else:
                if str(value) not in set(allowed.levels):
                    problems.append(f"{feature}={value} not in {list(allowed.levels)}")
        return problems

    def _validate_partition(self, columns: list[str]) -> None:
        actionable = self.actionable_features()
        if len(actionable) != len(set(actionable)):
            raise ValueError("actionable features are duplicated")
        overlap = set(actionable) & set(self.immutable)
        if overlap:
            raise ValueError(f"features are both actionable and immutable: {sorted(overlap)}")
        covered = set(actionable) | set(self.immutable)
        missing = [name for name in columns if name not in covered]
        extra = sorted(covered - set(columns))
        if missing or extra:
            raise ValueError(f"actionability mask does not partition the features: missing={missing} extra={extra}")
        for name, spec in self.ordered.items():
            shared = set(spec["ladder"]) & set(spec["off_ladder"])
            if shared:
                raise ValueError(f"{name} has levels on and off the ladder: {sorted(shared)}")
        unknown_numeric = [name for name in self.decrease_numeric if name not in NUMERIC]
        if unknown_numeric:
            raise ValueError(f"decrease-only features are not numeric: {unknown_numeric}")
        for name in list(self.ordered) + list(self.directional) + list(self.unordered):
            if name not in CATEGORICAL:
                raise ValueError(f"{name} is not a categorical feature")


def load_actionability(path) -> Actionability:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return Actionability(raw)


def _same(left, right, feature: str) -> bool:
    if feature in NUMERIC:
        return abs(float(left) - float(right)) <= 1e-4
    return str(left) == str(right)


def top_actionable(ranking: list[str], actionable: list[str], k: int) -> list[str]:
    allowed = set(actionable)
    filtered = [feature for feature in ranking if feature in allowed]
    return filtered[:k]


def train_minimums(train: pd.DataFrame, features: list[str]) -> dict[str, float]:
    return {feature: float(train[feature].min()) for feature in features}


def mean_absolute_deviations(train: pd.DataFrame, features: list[str]) -> dict[str, float]:
    deviations = {}
    for feature in features:
        center = float(train[feature].median())
        deviation = float(np.median(np.abs(train[feature].to_numpy(dtype=float) - center)))
        deviations[feature] = deviation if deviation > 0 else 1.0
    return deviations
