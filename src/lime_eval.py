"""Standard LIME explanations aggregated back to the original features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from src.data import CATEGORICAL, FEATURES, encode_frame, numpy_to_frame


def aggregate_weights(pairs: list[tuple[str, float]], feature_names: list[str] | None = None) -> dict[str, float]:
    names = feature_names or FEATURES
    totals = {name: 0.0 for name in names}
    ordered = sorted(names, key=len, reverse=True)
    for raw_name, weight in pairs:
        matched = next((name for name in ordered if name in raw_name), None)
        if matched is None:
            continue
        totals[matched] += abs(float(weight))
    return totals


def rank_features(weights: dict[str, float]) -> list[str]:
    return sorted(weights, key=lambda name: (-weights[name], name))


def make_predict_fn(model, levels: dict[str, list[str]]):
    class_order = [str(label) for label in model.classes_]

    def predict_fn(values: np.ndarray) -> np.ndarray:
        frame = numpy_to_frame(values, levels)
        probabilities = model.predict_proba(frame)
        indexes = [list(model.classes_).index(label) for label in class_order]
        return probabilities[:, indexes]

    return predict_fn


def _explainer(training: np.ndarray, levels: dict[str, list[str]], seed: int) -> LimeTabularExplainer:
    categorical_index = [FEATURES.index(name) for name in CATEGORICAL]
    categorical_names = {FEATURES.index(name): levels[name] for name in CATEGORICAL}
    return LimeTabularExplainer(
        training_data=training,
        feature_names=list(FEATURES),
        categorical_features=categorical_index,
        categorical_names=categorical_names,
        class_names=["bad", "good"],
        mode="classification",
        discretize_continuous=True,
        feature_selection="none",
        random_state=seed,
    )


def explain_instances(
    model,
    train: pd.DataFrame,
    rejected: pd.DataFrame,
    levels: dict[str, list[str]],
    seeds: list[int],
    num_samples: int,
) -> np.ndarray:
    """Return mean absolute LIME weights with shape (n_instances, n_features)."""
    training = encode_frame(train, levels)
    instances = encode_frame(rejected, levels)
    predict_fn = make_predict_fn(model, levels)
    totals = np.zeros((len(rejected), len(FEATURES)), dtype=float)
    bad_label = ["bad", "good"].index("bad")
    for seed in seeds:
        explainer = _explainer(training, levels, seed)
        for row_index in range(len(rejected)):
            explanation = explainer.explain_instance(
                instances[row_index],
                predict_fn,
                labels=(bad_label,),
                num_features=len(FEATURES),
                num_samples=num_samples,
            )
            weights = aggregate_weights(explanation.as_list(label=bad_label))
            totals[row_index] += [weights[name] for name in FEATURES]
            if row_index % 10 == 0:
                print(f"  LIME seed {seed}: instance {row_index + 1}/{len(rejected)}", flush=True)
    return totals / float(len(seeds))


def ranking_frame(model_name: str, rejected: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    rows = []
    for row_index in range(len(rejected)):
        instance = rejected.iloc[row_index]
        weight_map = {feature: float(weights[row_index, feature_index]) for feature_index, feature in enumerate(FEATURES)}
        ranking = rank_features(weight_map)
        for rank, feature in enumerate(ranking, start=1):
            rows.append(
                {
                    "model": model_name,
                    "test_index": int(instance["test_index"]),
                    "feature": feature,
                    "mean_abs_weight": weight_map[feature],
                    "rank": rank,
                }
            )
    return pd.DataFrame(rows)


def rq1_tables(
    model_name: str,
    rejected: pd.DataFrame,
    weights: np.ndarray,
    actionable: list[str],
    ks: list[int],
    slack_flags: list[dict[str, bool]],
) -> tuple[dict, pd.DataFrame]:
    allowed = set(actionable)
    per_instance = []
    for row_index in range(len(rejected)):
        instance = rejected.iloc[row_index]
        weight_map = {feature: float(weights[row_index, feature_index]) for feature_index, feature in enumerate(FEATURES)}
        ranking = rank_features(weight_map)
        total = sum(weight_map.values())
        actionable_weight = sum(value for feature, value in weight_map.items() if feature in allowed)
        actionable_positions = [position for position, feature in enumerate(ranking) if feature in allowed]
        record = {
            "model": model_name,
            "test_index": int(instance["test_index"]),
            "best_actionable_rank": int(actionable_positions[0] + 1),
            "actionable_weight_share": float(actionable_weight / total) if total else 0.0,
            "top_feature_actionable": bool(ranking[0] in allowed),
        }
        for k in ks:
            top = ranking[:k]
            record[f"actionable_proportion_k{k}"] = float(sum(feature in allowed for feature in top) / k)
        filtered = [feature for feature in ranking if feature in allowed]
        slack = slack_flags[row_index]
        for k in (1, 2, 3):
            picks = filtered[:k]
            record[f"no_slack_share_k{k}"] = float(sum(not slack[feature] for feature in picks) / len(picks))
        per_instance.append(record)
    frame = pd.DataFrame(per_instance)
    summary = {
        "model": model_name,
        "n": int(len(frame)),
        "actionable_weight_share": float(frame["actionable_weight_share"].mean()),
        "top_feature_actionable": float(frame["top_feature_actionable"].mean()),
        "mean_best_actionable_rank": float(frame["best_actionable_rank"].mean()),
    }
    for k in ks:
        summary[f"actionable_proportion_k{k}"] = float(frame[f"actionable_proportion_k{k}"].mean())
    for k in (1, 2, 3):
        summary[f"no_slack_share_k{k}"] = float(frame[f"no_slack_share_k{k}"].mean())
    return summary, frame
