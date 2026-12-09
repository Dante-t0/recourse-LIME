# recourse-LIME

This project evaluates whether standard LIME explanations identify actionable features, and whether the highest-ranked actionable features are a better set to change than a same-sized random set.

The data are the UCI German Credit table (`credit-g` on OpenML). The classifiers are a gradient boosting model and a random forest, trained on the same one-hot encoding. LIME is fit to every original feature. Non-actionable features are removed only after the explanation is built. Recourse search then runs under one frozen actionability mask, one query budget, and one cost function. The mask treats age, personal status and sex, and foreign-worker status as immutable.

The pre-specified comparison is the success-rate difference at three actionable features. Cost is compared only for applicants both searches can flip. A prediction flip inside the mask is not real-world causal recourse, and a miss means only that this search budget failed.

Kommiya Mothilal, Mahajan, Tan, and Sharma (AIES 2021) showed that unrestricted top-k LIME features often fail to flip German Credit predictions. This comparison adds the actionability filter, the matched random baseline, and cost.

## Run

From this directory, with the packages in `requirements.txt` installed:

```bash
python -m unittest tests.test_constraints
python -m src.run_experiment --mode smoke
python -m src.run_experiment --mode full
```

The full run writes `outputs/RESULTS.md`, the metric tables, and the two comparison plots. `outputs/smoke/` holds the short pipeline check.
