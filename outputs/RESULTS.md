# LIME recourse results

This run asks whether stock LIME rankings identify actionable German Credit features, and whether the highest-ranked actionable features are a better recourse set than a same-sized random set. Gradient boosting and a random forest are fit on the same one-hot encoding of a stratified 70/30 split of OpenML `credit-g`. LIME is fit on all original features and is not retrained after non-actionable features are removed. Rankings use the mean absolute weight over LIME seeds, after one-hot and bin weights are summed back to the 20 UCI attributes.

Recourse uses DiCE's random sampler (sample size 400, up to 15 returned counterfactuals). The probe query took 0.30s. dice-ml 0.12 does not apply proximity or sparsity weights inside the random method, so the study keeps the returned counterfactual with the lowest 0.5 * MAD cost + 0.5 * sparsity. Post-hoc sparsity search is off so continuous edits stay inside the permitted ranges. The same settings are used for every condition. features_to_vary is the only experimental difference.

A success is a counterfactual inside the frozen actionability mask that the same model labels `good`. It is not evidence that the change would work causally for an applicant. A failure means this search budget did not find such a counterfactual.

Kommiya Mothilal, Mahajan, Tan, and Sharma (AIES 2021) already showed that unrestricted top-k LIME features are often neither necessary nor sufficient to flip German Credit predictions. The comparison below adds the actionability filter, a size-matched random baseline, and cost.

## What counted as actionable

A feature is actionable when the applicant can change it at decision time. The mask was frozen in `config/actionability.yaml` before the full run. LIME still saw every feature. The recourse search could change only the actionable features, and only in the directions below. A feature already at its best feasible value stayed in the ranking, but the search could not move it.

### Actionable

- `checking_status`: only toward a higher balance, in the order `<0`, `0<=X<200`, `>=200`. `no checking` is off this ladder, so it cannot be moved to or from.
- `savings_status`: only toward higher savings, in the order `<100`, `100<=X<500`, `500<=X<1000`, `>=1000`. `no known savings` is off this ladder.
- `employment`: only toward longer employment, in the order `unemployed`, `<1`, `1<=X<4`, `4<=X<7`, `>=7`.
- `duration`, `credit_amount`, and `installment_commitment`: only decreases, and not below the minimum observed in the training set.
- `own_telephone`: only from `none` to `yes`.
- `housing`: any other level among `for free`, `own`, and `rent`.

### Not actionable

`age`, `personal_status`, `foreign_worker`, `credit_history`, `purpose`, `other_parties`, `other_payment_plans`, `existing_credits`, `num_dependents`, `job`, `property_magnitude`, and `residence_since`.

Age, personal status and sex, and foreign-worker status are protected attributes. The remaining immutable features are treated as fixed at application time: past credit history, the purpose of the loan, other parties and payment plans, the number of existing credits, the number of dependents, job category, property, and how long the person has lived at the current residence.

## Model performance

- gradient boosting: accuracy 0.767, ROC-AUC for the good class 0.812, predicted-bad rate 0.200 (60 of 300 test applicants).
- random forest: accuracy 0.757, ROC-AUC for the good class 0.814, predicted-bad rate 0.170 (51 of 300 test applicants).

## RQ1: Are LIME's top features actionable?

Actionable-weight share is the fraction of total absolute attribution on actionable features. The top-feature rate is the fraction of explanations whose single highest-ranked feature is actionable. There are 8 actionable features in the frozen mask.

### gradient boosting

- Explanations: 60
- Mean actionable-weight share: 0.507
- Top feature actionable: 0.817
- Mean rank of the best actionable feature: 1.25
- Share of the top 1 that are actionable: 0.817
- Share of the top 3 that are actionable: 0.661
- Share of the top 5 that are actionable: 0.557
- Share of the top-1 actionable picks with no remaining feasible slack: 0.017
- Share of the top-2 actionable picks with no remaining feasible slack: 0.025
- Share of the top-3 actionable picks with no remaining feasible slack: 0.050

### random forest

- Explanations: 51
- Mean actionable-weight share: 0.569
- Top feature actionable: 0.941
- Mean rank of the best actionable feature: 1.06
- Share of the top 1 that are actionable: 0.941
- Share of the top 3 that are actionable: 0.719
- Share of the top 5 that are actionable: 0.588
- Share of the top-1 actionable picks with no remaining feasible slack: 0.000
- Share of the top-2 actionable picks with no remaining feasible slack: 0.010
- Share of the top-3 actionable picks with no remaining feasible slack: 0.013

## RQ2 and RQ3: Recourse success, cost, and sparsity

The pre-specified primary contrast is the success-rate difference at k = 3: LIME's three highest-ranked actionable features minus the mean success of the random actionable subsets of size 3, on the same rejected applicants. Cost uses training-set MAD scaling for numeric changes plus 1 for each categorical change, and it is compared only where both searches flip the prediction. Random cost for a person is the mean cost of that person's successful random draws.

### gradient boosting

| Condition | Success rate | Median cost when successful | Median sparsity when successful |
| --- | --- | --- | --- |
| lime_k1 | 0.683 | 1.000 | 1.000 |
| lime_k2 | 0.833 | 1.000 | 1.000 |
| lime_k3 | 0.900 | 1.024 | 1.000 |
| random_k1 | 0.393 | 1.000 | 1.000 |
| random_k2 | 0.613 | 1.000 | 1.000 |
| random_k3 | 0.747 | 1.000 | 1.000 |
| all_actionable | 1.000 | 1.000 | 1.000 |

Primary success contrast at k = 3: 0.153 (95% bootstrap interval 0.077 to 0.237, n=60). LIME is higher on success rate by 0.153. The 95% interval lies above zero.

Paired cost contrast on joint successes (LIME minus random): -0.260 (95% bootstrap interval -0.711 to 0.175, n=53). The cost difference (LIME minus random) is -0.260. The 95% interval includes zero.

### random forest

| Condition | Success rate | Median cost when successful | Median sparsity when successful |
| --- | --- | --- | --- |
| lime_k1 | 0.725 | 1.000 | 1.000 |
| lime_k2 | 0.882 | 1.133 | 1.000 |
| lime_k3 | 0.961 | 1.333 | 1.000 |
| random_k1 | 0.408 | 1.000 | 1.000 |
| random_k2 | 0.635 | 1.000 | 1.000 |
| random_k3 | 0.792 | 1.080 | 1.000 |
| all_actionable | 1.000 | 1.022 | 1.000 |

Primary success contrast at k = 3: 0.169 (95% bootstrap interval 0.110 to 0.227, n=51). LIME is higher on success rate by 0.169. The 95% interval lies above zero.

Paired cost contrast on joint successes (LIME minus random): -0.107 (95% bootstrap interval -0.509 to 0.238, n=49). The cost difference (LIME minus random) is -0.107. The 95% interval includes zero.

## Limits

The lists above are a modeling choice. Features already at a feasible bound stay in the ranking, and the search cannot move them. LIME was not modified. Search misses are limited to this query budget. Prediction flips inside the mask are not real-world recourse.
