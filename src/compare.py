"""Paired comparisons, plots, and the results writeup."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def paired_bootstrap(left: np.ndarray, right: np.ndarray, n_boot: int, seed: int) -> dict:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    observed = float(left.mean() - right.mean())
    rng = np.random.default_rng(seed)
    if len(left) == 0:
        return {"estimate": observed, "ci_low": None, "ci_high": None, "n": 0}
    draws = rng.integers(0, len(left), size=(n_boot, len(left)))
    differences = left[draws].mean(axis=1) - right[draws].mean(axis=1)
    low, high = np.quantile(differences, [0.025, 0.975])
    return {
        "estimate": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "n": int(len(left)),
    }


def _per_instance_rate(frame: pd.DataFrame) -> pd.Series:
    return frame.groupby("test_index")["success"].mean()


def condition_summary(frame: pd.DataFrame, condition: str) -> dict:
    subset = frame.loc[frame["condition"] == condition]
    rates = _per_instance_rate(subset)
    successes = subset.loc[subset["success"] == 1]
    return {
        "condition": condition,
        "n": int(rates.shape[0]),
        "success_rate": float(rates.mean()) if len(rates) else None,
        "median_cost_among_successes": float(successes["cost"].median()) if len(successes) else None,
        "median_sparsity_among_successes": float(successes["sparsity"].median()) if len(successes) else None,
    }


def primary_contrast(frame: pd.DataFrame, k: int, n_boot: int, seed: int) -> dict:
    lime = frame.loc[frame["condition"] == f"lime_k{k}"].set_index("test_index").sort_index()
    random_rates = _per_instance_rate(frame.loc[frame["condition"] == f"random_k{k}"]).sort_index()
    aligned = lime.index.intersection(random_rates.index)
    success = paired_bootstrap(
        lime.loc[aligned, "success"].to_numpy(),
        random_rates.loc[aligned].to_numpy(),
        n_boot,
        seed,
    )
    lime_success = lime.loc[aligned, "success"].astype(bool)
    random_rows = frame.loc[(frame["condition"] == f"random_k{k}") & (frame["success"] == 1)]
    random_cost = random_rows.groupby("test_index")["cost"].mean()
    joint = aligned[lime_success.loc[aligned].to_numpy() & aligned.isin(random_cost.index)]
    if len(joint):
        cost = paired_bootstrap(
            lime.loc[joint, "cost"].to_numpy(dtype=float),
            random_cost.loc[joint].to_numpy(dtype=float),
            n_boot,
            seed + 1,
        )
    else:
        cost = {"estimate": None, "ci_low": None, "ci_high": None, "n": 0}
    return {"k": k, "success": success, "cost_on_joint_success": cost}


def plot_success(model_frames: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, len(model_frames), figsize=(5.2 * len(model_frames), 4.2), squeeze=False)
    for axis, (model_name, frame) in zip(axes[0], model_frames.items()):
        ks = [1, 2, 3]
        lime_rates = []
        random_rates = []
        for k in ks:
            lime_rates.append(condition_summary(frame, f"lime_k{k}")["success_rate"])
            random_rates.append(condition_summary(frame, f"random_k{k}")["success_rate"])
        all_rate = condition_summary(frame, "all_actionable")["success_rate"]
        axis.plot(ks, lime_rates, marker="o", label="LIME top k")
        axis.plot(ks, random_rates, marker="o", label="Random k")
        if all_rate is not None:
            axis.axhline(all_rate, linestyle="--", label="All actionable")
        axis.set_xticks(ks)
        axis.set_ylim(-0.05, 1.05)
        axis.set_xlabel("Actionable features the search may change")
        axis.set_ylabel("Recourse success rate")
        axis.set_title(model_name.replace("_", " "))
        axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_costs(model_frames: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, len(model_frames), figsize=(5.2 * len(model_frames), 4.2), squeeze=False)
    for axis, (model_name, frame) in zip(axes[0], model_frames.items()):
        lime = frame.loc[frame["condition"] == "lime_k3"].set_index("test_index")
        random_rows = frame.loc[(frame["condition"] == "random_k3") & (frame["success"] == 1)]
        random_cost = random_rows.groupby("test_index")["cost"].mean()
        joint = lime.index[(lime["success"] == 1) & lime.index.isin(random_cost.index)]
        if len(joint) == 0:
            axis.text(0.5, 0.5, "No joint successes at k = 3", ha="center", va="center")
            axis.set_axis_off()
        else:
            axis.boxplot(
                [lime.loc[joint, "cost"].to_numpy(dtype=float), random_cost.loc[joint].to_numpy(dtype=float)],
                tick_labels=["LIME top 3", "Random 3"],
            )
            axis.set_ylabel("MAD cost on joint successes")
        axis.set_title(model_name.replace("_", " "))
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _fmt(value, digits=3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def _interval(result: dict) -> str:
    if result.get("ci_low") is None:
        return "n/a"
    return f"{_fmt(result['estimate'])} (95% bootstrap interval {_fmt(result['ci_low'])} to {_fmt(result['ci_high'])}, n={result['n']})"


def _direction(result: dict, quantity: str) -> str:
    if result.get("ci_low") is None:
        return f"There are not enough paired cases to compare {quantity}."
    estimate = result["estimate"]
    low = result["ci_low"]
    high = result["ci_high"]
    if low > 0:
        return (
            f"LIME is higher on {quantity} by {_fmt(estimate)}. "
            f"The 95% interval lies above zero."
        )
    if high < 0:
        return (
            f"Random selection is higher on {quantity} by {_fmt(-estimate)}. "
            f"The 95% interval lies below zero."
        )
    return (
        f"The {quantity} difference (LIME minus random) is {_fmt(estimate)}. "
        f"The 95% interval includes zero."
    )


def _actionability_lines() -> list[str]:
    return [
        "## What counted as actionable",
        "",
        "A feature is actionable when the applicant can change it at decision time. The mask was frozen in `config/actionability.yaml` before the full run. LIME still saw every feature. The recourse search could change only the actionable features, and only in the directions below. A feature already at its best feasible value stayed in the ranking, but the search could not move it.",
        "",
        "### Actionable",
        "",
        "- `checking_status`: only toward a higher balance, in the order `<0`, `0<=X<200`, `>=200`. `no checking` is off this ladder, so it cannot be moved to or from.",
        "- `savings_status`: only toward higher savings, in the order `<100`, `100<=X<500`, `500<=X<1000`, `>=1000`. `no known savings` is off this ladder.",
        "- `employment`: only toward longer employment, in the order `unemployed`, `<1`, `1<=X<4`, `4<=X<7`, `>=7`.",
        "- `duration`, `credit_amount`, and `installment_commitment`: only decreases, and not below the minimum observed in the training set.",
        "- `own_telephone`: only from `none` to `yes`.",
        "- `housing`: any other level among `for free`, `own`, and `rent`.",
        "",
        "### Not actionable",
        "",
        "`age`, `personal_status`, `foreign_worker`, `credit_history`, `purpose`, `other_parties`, `other_payment_plans`, `existing_credits`, `num_dependents`, `job`, `property_magnitude`, and `residence_since`.",
        "",
        "Age, personal status and sex, and foreign-worker status are protected attributes. The remaining immutable features are treated as fixed at application time: past credit history, the purpose of the loan, other parties and payment plans, the number of existing credits, the number of dependents, job category, property, and how long the person has lived at the current residence.",
        "",
    ]


def write_results(
    path: Path,
    model_metrics: dict,
    rq1: dict,
    summaries: dict,
    contrasts: dict,
    backend_note: str,
    n_actionable: int,
) -> None:
    lines = [
        "# LIME recourse results",
        "",
        "This run asks whether stock LIME rankings identify actionable German Credit features, and whether the highest-ranked actionable features are a better recourse set than a same-sized random set. Gradient boosting and a random forest are fit on the same one-hot encoding of a stratified 70/30 split of OpenML `credit-g`. LIME is fit on all original features and is not retrained after non-actionable features are removed. Rankings use the mean absolute weight over LIME seeds, after one-hot and bin weights are summed back to the 20 UCI attributes.",
        "",
        backend_note,
        "",
        "A success is a counterfactual inside the frozen actionability mask that the same model labels `good`. It is not evidence that the change would work causally for an applicant. A failure means this search budget did not find such a counterfactual.",
        "",
        "Kommiya Mothilal, Mahajan, Tan, and Sharma (AIES 2021) already showed that unrestricted top-k LIME features are often neither necessary nor sufficient to flip German Credit predictions. The comparison below adds the actionability filter, a size-matched random baseline, and cost.",
        "",
        *_actionability_lines(),
        "## Model performance",
        "",
    ]
    for name, metrics in model_metrics.items():
        lines.append(
            f"- {name.replace('_', ' ')}: accuracy {_fmt(metrics['accuracy'])}, "
            f"ROC-AUC for the good class {_fmt(metrics['roc_auc_good'])}, "
            f"predicted-bad rate {_fmt(metrics['predicted_bad_rate'])} "
            f"({metrics['n_predicted_bad']} of {metrics['n_test']} test applicants)."
        )
    lines.extend(["", "## RQ1: Are LIME's top features actionable?", ""])
    lines.append(
        "Actionable-weight share is the fraction of total absolute attribution on actionable features. "
        "The top-feature rate is the fraction of explanations whose single highest-ranked feature is actionable. "
        f"There are {n_actionable} actionable features in the frozen mask."
    )
    lines.append("")
    for name, summary in rq1.items():
        lines.append(f"### {name.replace('_', ' ')}")
        lines.append("")
        lines.append(f"- Explanations: {summary['n']}")
        lines.append(f"- Mean actionable-weight share: {_fmt(summary['actionable_weight_share'])}")
        lines.append(f"- Top feature actionable: {_fmt(summary['top_feature_actionable'])}")
        lines.append(f"- Mean rank of the best actionable feature: {_fmt(summary['mean_best_actionable_rank'], 2)}")
        for k in (1, 3, 5):
            lines.append(
                f"- Share of the top {k} that are actionable: {_fmt(summary[f'actionable_proportion_k{k}'])}"
            )
        for k in (1, 2, 3):
            lines.append(
                f"- Share of the top-{k} actionable picks with no remaining feasible slack: "
                f"{_fmt(summary[f'no_slack_share_k{k}'])}"
            )
        lines.append("")
    lines.extend(
        [
            "## RQ2 and RQ3: Recourse success, cost, and sparsity",
            "",
            "The pre-specified primary contrast is the success-rate difference at k = 3: LIME's three highest-ranked actionable features minus the mean success of the random actionable subsets of size 3, on the same rejected applicants. Cost uses training-set MAD scaling for numeric changes plus 1 for each categorical change, and it is compared only where both searches flip the prediction. Random cost for a person is the mean cost of that person's successful random draws.",
            "",
        ]
    )
    for name, rows in summaries.items():
        lines.append(f"### {name.replace('_', ' ')}")
        lines.append("")
        lines.append("| Condition | Success rate | Median cost when successful | Median sparsity when successful |")
        lines.append("| --- | --- | --- | --- |")
        for row in rows:
            lines.append(
                f"| {row['condition']} | {_fmt(row['success_rate'])} | "
                f"{_fmt(row['median_cost_among_successes'])} | "
                f"{_fmt(row['median_sparsity_among_successes'])} |"
            )
        contrast = contrasts[name]
        lines.append("")
        lines.append(
            f"Primary success contrast at k = 3: {_interval(contrast['success'])}. "
            f"{_direction(contrast['success'], 'success rate')}"
        )
        lines.append("")
        lines.append(
            f"Paired cost contrast on joint successes (LIME minus random): {_interval(contrast['cost_on_joint_success'])}. "
            f"{_direction(contrast['cost_on_joint_success'], 'cost')}"
        )
        lines.append("")
    lines.extend(
        [
            "## Limits",
            "",
            "The lists above are a modeling choice. Features already at a feasible bound stay in the ranking, and the search cannot move them. LIME was not modified. Search misses are limited to this query budget. Prediction flips inside the mask are not real-world recourse.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def dump_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
