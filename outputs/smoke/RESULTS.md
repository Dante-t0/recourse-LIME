# LIME recourse results

This run asks whether stock LIME rankings identify actionable German Credit features, and whether the highest-ranked actionable features are a better recourse set than a same-sized random set. Gradient boosting and a random forest are fit on the same one-hot encoding of a stratified 70/30 split of OpenML `credit-g`. LIME is fit on all original features and is not retrained after non-actionable features are removed. Rankings use the mean absolute weight over LIME seeds, after one-hot and bin weights are summed back to the 20 UCI attributes.

Recourse uses DiCE's random sampler (sample size 400, up to 15 returned counterfactuals). The probe query took 0.37s. dice-ml 0.12 does not apply proximity or sparsity weights inside the random method, so the study keeps the returned counterfactual with the lowest 0.5 * MAD cost + 0.5 * sparsity. Post-hoc sparsity search is off so continuous edits stay inside the permitted ranges. The same settings are used for every condition. features_to_vary is the only experimental difference.

A success is a counterfactual inside the frozen actionability mask that the same model labels `good`. It is not evidence that the change would work causally for an applicant. A failure means this search budget did not find such a counterfactual.

Kommiya Mothilal, Mahajan, Tan, and Sharma (AIES 2021) already showed that unrestricted top-k LIME features are often neither necessary nor sufficient to flip German Credit predictions. The comparison below adds the actionability filter, a size-matched random baseline, and cost.

## Model performance

- gradient boosting: accuracy 0.767, ROC-AUC for the good class 0.812, predicted-bad rate 0.200 (60 of 300 test applicants).
- random forest: accuracy 0.757, ROC-AUC for the good class 0.814, predicted-bad rate 0.170 (51 of 300 test applicants).

## RQ1: Are LIME's top features actionable?

Actionable-weight share is the fraction of total absolute attribution on actionable features. The top-feature rate is the fraction of explanations whose single highest-ranked feature is actionable. There are 8 actionable features in the frozen mask.

### gradient boosting

- Explanations: 15
- Mean actionable-weight share: 0.545
- Top feature actionable: 1.000
- Mean rank of the best actionable feature: 1.00
- Share of the top 1 that are actionable: 1.000
- Share of the top 3 that are actionable: 0.689
- Share of the top 5 that are actionable: 0.547
- Share of the top-1 actionable picks with no remaining feasible slack: 0.067
- Share of the top-2 actionable picks with no remaining feasible slack: 0.033
- Share of the top-3 actionable picks with no remaining feasible slack: 0.067

### random forest

- Explanations: 15
- Mean actionable-weight share: 0.577
- Top feature actionable: 1.000
- Mean rank of the best actionable feature: 1.00
- Share of the top 1 that are actionable: 1.000
- Share of the top 3 that are actionable: 0.711
- Share of the top 5 that are actionable: 0.533
- Share of the top-1 actionable picks with no remaining feasible slack: 0.000
- Share of the top-2 actionable picks with no remaining feasible slack: 0.000
- Share of the top-3 actionable picks with no remaining feasible slack: 0.022

## RQ2 and RQ3: Recourse success, cost, and sparsity

The pre-specified primary contrast is the success-rate difference at k = 3: LIME's three highest-ranked actionable features minus the mean success of the random actionable subsets of size 3, on the same rejected applicants. Cost uses training-set MAD scaling for numeric changes plus 1 for each categorical change, and it is compared only where both searches flip the prediction. Random cost for a person is the mean cost of that person's successful random draws.

### gradient boosting

| Condition | Success rate | Median cost when successful | Median sparsity when successful |
| --- | --- | --- | --- |
| lime_k1 | 0.733 | 1.000 | 1.000 |
| lime_k2 | 0.933 | 1.513 | 1.000 |
| lime_k3 | 0.933 | 1.373 | 1.000 |
| random_k1 | 0.267 | 1.000 | 1.000 |
| random_k2 | 0.467 | 0.500 | 1.000 |
| random_k3 | 0.733 | 1.000 | 1.000 |
| all_actionable | 1.000 | 1.000 | 1.000 |

Primary success contrast at k = 3: 0.200 (95% bootstrap interval -0.067 to 0.467, n=15). The success rate difference (LIME minus random) is 0.200. The 95% interval includes zero.

Paired cost contrast on joint successes (LIME minus random): -1.187 (95% bootstrap interval -3.236 to 0.381, n=10). The cost difference (LIME minus random) is -1.187. The 95% interval includes zero.

### random forest

| Condition | Success rate | Median cost when successful | Median sparsity when successful |
| --- | --- | --- | --- |
| lime_k1 | 0.667 | 1.000 | 1.000 |
| lime_k2 | 1.000 | 1.000 | 1.000 |
| lime_k3 | 1.000 | 1.272 | 2.000 |
| random_k1 | 0.133 | 1.000 | 1.000 |
| random_k2 | 0.467 | 1.000 | 1.000 |
| random_k3 | 0.600 | 1.700 | 1.000 |
| all_actionable | 1.000 | 1.333 | 1.000 |

Primary success contrast at k = 3: 0.400 (95% bootstrap interval 0.133 to 0.667, n=15). LIME is higher on success rate by 0.400. The 95% interval lies above zero.

Paired cost contrast on joint successes (LIME minus random): -0.368 (95% bootstrap interval -0.867 to 0.132, n=9). The cost difference (LIME minus random) is -0.368. The 95% interval includes zero.

## Limits

The actionability list is a modeling choice, including which ordered categories count as improvements and the decision to leave protected attributes unchanged. Housing may change to any other level. Features that are already at a feasible bound stay in the ranking, and the search cannot move them. LIME was not modified. Search misses are limited to this query budget. Prediction flips inside the mask are not real-world recourse.
