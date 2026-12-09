"""Run the LIME recourse comparison."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.actionability import load_actionability, mean_absolute_deviations, top_actionable, train_minimums
from src.compare import condition_summary, dump_json, plot_costs, plot_success, primary_contrast, write_results
from src.data import FEATURES, NUMERIC, category_levels, load_credit_g, split_frame
from src.lime_eval import explain_instances, ranking_frame, rank_features, rq1_tables
from src.models import evaluate_model, fit_model, make_pipeline
from src.recourse import DiceSearch, MatchedRandomSearch, change_cost, sparsity_count

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("lime_k1", "lime_k2", "lime_k3", "random_k1", "random_k2", "random_k3", "all_actionable")


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _ranking_for_row(weights: np.ndarray, row_index: int) -> list[str]:
    weight_map = {feature: float(weights[row_index, index]) for index, feature in enumerate(FEATURES)}
    return rank_features(weight_map)


def _random_features(actionable: list[str], k: int, test_index: int, draw: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed + 100_000 + int(test_index) * 100 + k * 10 + draw)
    return [str(feature) for feature in rng.choice(actionable, size=k, replace=False)]


def _search_seed(seed: int, model_name: str, test_index: int, condition: str, draw: int) -> int:
    model_code = 0 if model_name == "gradient_boosting" else 1
    condition_code = CONDITIONS.index(condition)
    return int(seed + model_code * 1_000_000 + int(test_index) * 1_000 + condition_code * 20 + draw)


def _record_search(searcher, mask, original, vary, permitted, train_mins, mads, epsilon, seed) -> dict:
    found = searcher.search(original, vary, permitted, seed)
    if found.counterfactual is None:
        return {"success": 0, "cost": np.nan, "sparsity": np.nan}
    problems = mask.violations(original, found.counterfactual, vary, train_mins)
    if problems:
        raise RuntimeError(f"counterfactual violated constraints: {problems}")
    return {
        "success": 1,
        "cost": change_cost(original, found.counterfactual, mads),
        "sparsity": sparsity_count(original, found.counterfactual, mads, epsilon),
    }


def _probe_backend(config, train, model, rejected, mask, train_mins, mads):
    actionable = mask.actionable_features()
    if rejected.empty:
        return "matched", "No rejected applicants were available to probe DiCE."
    instance = rejected.iloc[0]
    vary = actionable[:3]
    permitted = mask.permitted_map(instance, vary, train_mins)
    try:
        searcher = DiceSearch(
            train=train,
            model=model,
            mads=mads,
            sample_size=int(config["dice_sample_size"]),
            pool_size=int(config["dice_pool_size"]),
            proximity_weight=float(config["proximity_weight"]),
            sparsity_weight=float(config["sparsity_weight"]),
            sparsity_epsilon=float(config["sparsity_epsilon"]),
        )
        started = time.perf_counter()
        found = searcher.search(instance, vary, permitted, seed=1)
        elapsed = time.perf_counter() - started
    except Exception as exc:
        return "matched", (
            "DiCE could not apply per-person permitted ranges "
            f"({type(exc).__name__}: {exc}). Every condition uses the matched random search instead."
        )
    if found.counterfactual is not None:
        problems = mask.violations(instance, found.counterfactual, vary, train_mins)
        if problems:
            return "matched", (
                "DiCE returned a counterfactual outside the actionability mask "
                f"({problems[0]}). Every condition uses the matched random search instead."
            )
    limit = float(config["dice_slow_seconds"])
    if elapsed > limit:
        return "matched", (
            f"One DiCE query took {elapsed:.2f}s, above the {limit:.2f}s budget needed to finish "
            "both models. Every condition uses the matched random search with the same sample count, "
            "permitted ranges, and 0.5/0.5 proximity and sparsity score."
        )
    return "dice", (
        "Recourse uses DiCE's random sampler "
        f"(sample size {config['dice_sample_size']}, up to {config['dice_pool_size']} returned counterfactuals). "
        "The probe query took "
        f"{elapsed:.2f}s. dice-ml 0.12 does not apply proximity or sparsity weights inside the random method, "
        "so the study keeps the returned counterfactual with the lowest 0.5 * MAD cost + 0.5 * sparsity. "
        "Post-hoc sparsity search is off so continuous edits stay inside the permitted ranges. "
        "The same settings are used for every condition. "
        f"features_to_vary is the only experimental difference."
    )


def _make_searcher(backend, config, train, model, mads):
    if backend == "dice":
        return DiceSearch(
            train=train,
            model=model,
            mads=mads,
            sample_size=int(config["dice_sample_size"]),
            pool_size=int(config["dice_pool_size"]),
            proximity_weight=float(config["proximity_weight"]),
            sparsity_weight=float(config["sparsity_weight"]),
            sparsity_epsilon=float(config["sparsity_epsilon"]),
        )
    return MatchedRandomSearch(
        model=model,
        mads=mads,
        n_samples=int(config["matched_samples"]),
        proximity_weight=float(config["proximity_weight"]),
        sparsity_weight=float(config["sparsity_weight"]),
        sparsity_epsilon=float(config["sparsity_epsilon"]),
    )


def _recourse_grid(
    model_name,
    searcher,
    mask,
    rejected,
    weights,
    train_mins,
    mads,
    config,
    checkpoint: Path,
) -> pd.DataFrame:
    actionable = mask.actionable_features()
    ks = [int(k) for k in config["recourse_ks"]]
    draws = int(config["random_draws"])
    epsilon = float(config["sparsity_epsilon"])
    seed = int(config["seed"])
    rows = []
    for row_index in range(len(rejected)):
        instance = rejected.iloc[row_index]
        test_index = int(instance["test_index"])
        ranking = _ranking_for_row(weights, row_index)
        plans = []
        for k in ks:
            plans.append((f"lime_k{k}", top_actionable(ranking, actionable, k), 0))
        for k in ks:
            for draw in range(draws):
                plans.append((f"random_k{k}", _random_features(actionable, k, test_index, draw, seed), draw))
        plans.append(("all_actionable", list(actionable), 0))
        for condition, vary, draw in plans:
            permitted = mask.permitted_map(instance, vary, train_mins)
            outcome = _record_search(
                searcher,
                mask,
                instance,
                vary,
                permitted,
                train_mins,
                mads,
                epsilon,
                _search_seed(seed, model_name, test_index, condition, draw),
            )
            no_slack = sum(not permitted[feature].has_slack for feature in vary)
            rows.append(
                {
                    "model": model_name,
                    "test_index": test_index,
                    "condition": condition,
                    "draw": int(draw),
                    "features": "|".join(vary),
                    "n_varied": len(vary),
                    "no_slack_features": int(no_slack),
                    "success": int(outcome["success"]),
                    "cost": outcome["cost"],
                    "sparsity": outcome["sparsity"],
                }
            )
        if (row_index + 1) % 5 == 0 or row_index + 1 == len(rejected):
            pd.DataFrame(rows).to_csv(checkpoint, index=False)
            print(f"  {model_name} recourse {row_index + 1}/{len(rejected)}", flush=True)
    return pd.DataFrame(rows)


def run(mode: str, backend_choice: str) -> None:
    config = _load_yaml(ROOT / "config" / "experiment.yaml")
    if mode == "smoke":
        config["lime_seeds"] = int(config["smoke"]["lime_seeds"])
        config["random_draws"] = int(config["smoke"]["random_draws"])
    mask = load_actionability(ROOT / "config" / "actionability.yaml")
    frame = load_credit_g()
    levels = category_levels(frame)
    train, test = split_frame(frame, float(config["test_size"]), int(config["seed"]))
    train_mins = train_minimums(train, mask.decrease_numeric)
    mads = mean_absolute_deviations(train, NUMERIC)
    output = ROOT / "outputs" / "smoke" if mode == "smoke" else ROOT / "outputs"
    output.mkdir(parents=True, exist_ok=True)

    fitted = {}
    metrics = {}
    rejected = {}
    for model_name in config["models"]:
        pipeline = fit_model(make_pipeline(model_name, int(config["seed"])), train)
        model_metrics, rejected_rows = evaluate_model(pipeline, test)
        if mode == "smoke":
            rejected_rows = rejected_rows.head(int(config["smoke"]["n_instances"])).reset_index(drop=True)
        fitted[model_name] = pipeline
        metrics[model_name] = model_metrics
        rejected[model_name] = rejected_rows
        print(
            f"{model_name}: accuracy {model_metrics['accuracy']:.3f}, "
            f"predicted bad {model_metrics['n_predicted_bad']}",
            flush=True,
        )
    dump_json(output / "model_metrics.json", metrics)

    first_model = config["models"][0]
    if backend_choice == "auto":
        backend, backend_note = _probe_backend(
            config, train, fitted[first_model], rejected[first_model], mask, train_mins, mads
        )
    elif backend_choice == "dice":
        backend, backend_note = "dice", "Backend forced to DiCE random."
    else:
        backend, backend_note = "matched", (
            "Every condition uses the matched random search with the same sample count, "
            "permitted ranges, and 0.5/0.5 proximity and sparsity score."
        )
    print(backend_note, flush=True)
    dump_json(output / "run_meta.json", {"mode": mode, "backend": backend, "note": backend_note})

    rq1 = {}
    instance_frames = []
    ranking_frames = []
    recourse_frames = {}
    seeds = list(range(int(config["lime_seeds"])))
    for model_name in config["models"]:
        rows = rejected[model_name]
        if rows.empty:
            print(f"{model_name} predicted no bad test cases", flush=True)
            continue
        print(f"Explaining {model_name} ({len(rows)} rejected test applicants)", flush=True)
        weights = explain_instances(
            fitted[model_name],
            train,
            rows,
            levels,
            seeds,
            int(config["lime_num_samples"]),
        )
        ranking_frames.append(ranking_frame(model_name, rows, weights))
        slack_flags = []
        for row_index in range(len(rows)):
            slack_flags.append(
                {
                    feature: mask.has_slack(feature, rows.iloc[row_index][feature], train_mins)
                    for feature in mask.actionable_features()
                }
            )
        summary, per_instance = rq1_tables(
            model_name,
            rows,
            weights,
            mask.actionable_features(),
            [int(k) for k in config["rq1_ks"]],
            slack_flags,
        )
        rq1[model_name] = summary
        instance_frames.append(per_instance)
        searcher = _make_searcher(backend, config, train, fitted[model_name], mads)
        print(f"Recourse grid for {model_name} with {searcher.name}", flush=True)
        recourse_frames[model_name] = _recourse_grid(
            model_name,
            searcher,
            mask,
            rows,
            weights,
            train_mins,
            mads,
            config,
            output / f"recourse_{model_name}.csv",
        )

    if ranking_frames:
        pd.concat(ranking_frames, ignore_index=True).to_csv(output / "lime_rankings.csv", index=False)
    if instance_frames:
        pd.concat(instance_frames, ignore_index=True).to_csv(output / "rq1_instances.csv", index=False)
    dump_json(output / "rq1_summary.json", rq1)
    if recourse_frames:
        pd.concat(recourse_frames.values(), ignore_index=True).to_csv(output / "recourse_results.csv", index=False)

    summaries = {}
    contrasts = {}
    order = ["lime_k1", "lime_k2", "lime_k3", "random_k1", "random_k2", "random_k3", "all_actionable"]
    for model_name, frame in recourse_frames.items():
        summaries[model_name] = [condition_summary(frame, condition) for condition in order]
        contrasts[model_name] = primary_contrast(
            frame,
            int(config["primary_k"]),
            int(config["bootstrap_resamples"]),
            int(config["seed"]),
        )
    dump_json(output / "comparison.json", {"summaries": summaries, "contrasts": contrasts})
    if recourse_frames:
        plot_success(recourse_frames, output / "success_rate_vs_k.png")
        plot_costs(recourse_frames, output / "cost_k3.png")
    write_results(
        output / "RESULTS.md",
        {name: metrics[name] for name in rq1},
        rq1,
        summaries,
        contrasts,
        backend_note,
        len(mask.actionable_features()),
    )
    print(f"Wrote {output / 'RESULTS.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LIME recourse experiment")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--backend", choices=["auto", "dice", "matched"], default="auto")
    args = parser.parse_args()
    run(args.mode, args.backend)


if __name__ == "__main__":
    main()
