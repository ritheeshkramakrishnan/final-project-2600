# Results

[Home](Home) | [Data](Data) | [Methods](Methods) | **Results** | [Discussion](Discussion)

All numbers come from [`results/metrics.json`](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/blob/main/results/metrics.json), produced by [`src/model.py`](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/blob/main/src/model.py). The test set has 6,000 clients, of whom 1,327 defaulted.

## Headline Metrics (held-out test set)

| Model | ROC-AUC | PR-AUC | Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Baseline (always "no default") | 0.500 | 0.221 | — | 0.779 | — | 0.000 | 0.000 |
| Logistic Regression | 0.750 | 0.497 | 0.58 | 0.775 | 0.491 | 0.543 | 0.516 |
| **Random Forest** | **0.778** | **0.556** | 0.56 | **0.785** | **0.513** | **0.574** | **0.541** |

Cross-validation AUC (5-fold, training set) was 0.764 ± 0.006 for LR and 0.786 ± 0.005 for RF. Test AUC came in about 0.01 below CV for both models. The models generalize consistently, and the RF lead holds in both settings.

**Read the accuracy column carefully.** Logistic regression's 77.5% accuracy is *below* the useless baseline's 77.9%, yet LR is far more useful because it catches 54% of defaulters instead of 0%. Accuracy misleads on imbalanced data.

## ROC and Precision-Recall Curves

![ROC and PR curves](https://raw.githubusercontent.com/ritheeshkramakrishnan/cse2600-credit-default/main/figures/model_roc_pr.png)

- The RF curve sits above LR across nearly the whole ROC range. The gap is not concentrated at one operating point.
- In PR space the gap is wider (0.556 vs. 0.497 average precision). RF's advantage is largest among the highest-risk clients, which is where a bank would act first.
- **Business framing:** if the bank reviews the 20% of clients each model ranks as riskiest, RF captures 50.9% of all defaulters and LR captures 48.2%.

## Confusion Matrices

![Confusion matrices](https://raw.githubusercontent.com/ritheeshkramakrishnan/cse2600-credit-default/main/figures/model_confusion.png)

| | Logistic Regression | Random Forest | Difference |
|---|---|---|---|
| Defaulters caught (TP) | 720 | 761 | **+41** |
| Defaulters missed (FN) | 607 | 566 | −41 |
| False alarms (FP) | 746 | 723 | **−23** |
| Correctly cleared (TN) | 3,927 | 3,950 | +23 |

Random forest is better in *both* directions at once. It catches more defaulters and raises fewer false alarms, so the improvement isn't just a different trade-off along the same curve.

## Is the Gap Real? (Bootstrap)

Across 1,000 bootstrap resamples of the test set, AUC(RF) − AUC(LR) had:
- mean **+0.028**
- 95% CI **[+0.020, +0.036]**

RF won in 100% of resamples. The interval excludes zero, so the improvement is not a lucky split.

## What Drives the Predictions

![Feature importance](https://raw.githubusercontent.com/ritheeshkramakrishnan/cse2600-credit-default/main/figures/model_importance.png)

**Both models agree on the top three:** `PAY_1` (September status), `MAX_DELAY` (worst delay), and `N_LATE` (number of late months). Every one of these is a delinquency feature.

- **Random forest.** Shuffling `PAY_1` alone drops test AUC by 0.017, almost twice as much as any other feature. The utilization features we engineered (`AVG_UTIL`, `UTIL_1`) come in 4th and 5th, ahead of every raw bill column except September's.
- **Logistic regression.**
  - `N_LATE` has the largest coefficient: +0.63 log-odds per standard deviation, which multiplies the odds of default by about 1.9.
  - Higher `LIMIT_BAL` lowers risk (−0.17).
  - `PAY_2`, `PAY_3`, and `PAY_4` get *negative* coefficients, which seems to say being late in June raises the odds of *not* defaulting. That isn't a real effect. Those columns are highly redundant with `N_LATE` and `MAX_DELAY`, so the model shifts weight between correlated inputs (multicollinearity). It's a concrete example of why LR coefficients must be read with care when features overlap. Random forest, which has no coefficients, doesn't show this artifact.
- **Demographics barely register in either model.** `FEMALE`, `AGE`, and `MARRIAGE` are absent from both top-12 lists. `EDUCATION_other` appears for LR only because that small group has a 5.7% default rate.

## The Interaction Random Forest Learned

![Partial dependence on PAY_1 and UTIL_1](https://raw.githubusercontent.com/ritheeshkramakrishnan/cse2600-credit-default/main/figures/model_interaction.png)

The plot shows the RF's average predicted risk as `PAY_1` and `UTIL_1` vary together, with every other feature left at its observed values.
- **Most of the change runs along the `PAY_1` axis.** Risk climbs steeply between 0 and 2 months late, then flattens out. This is the step that logistic regression can only approximate with a straight line in log-odds.
- **The effect of utilization depends on delinquency.** For clients who are not late, risk rises from about 0.39 to 0.42 once utilization passes about 65%. For clients two or more months late, the jump happens at about 80% utilization (0.50 to 0.53+).
- The predicted values are on the class-weighted scale; see calibration below. Read the *shape*, not the absolute levels.

This is the specific non-linearity that explains RF's advantage. Default risk is a step function of delinquency, adjusted by utilization in a way that depends on the delinquency level.

## Calibration

![Calibration curves](https://raw.githubusercontent.com/ritheeshkramakrishnan/cse2600-credit-default/main/figures/model_calibration.png)

**Both models over-predict risk.** When RF says 0.86, the observed default rate is 0.68; when either model says 0.2, it is about 0.06. This is expected, not a bug. `class_weight="balanced"` deliberately inflates the minority class during training, which shifts probabilities upward.
- **It doesn't affect AUC or the confusion matrices**, which depend only on how clients are ranked.
- **It does matter if a bank wants to use the output as a literal probability**, for example to compute expected loss. In that case the scores would need recalibration (see [Discussion](Discussion)).

## Which Method Is Preferable?

**Random forest, for this problem.**
- It wins on every metric, with a statistically clear AUC gap of +0.028.
- It catches 41 more defaulters and raises 23 fewer false alarms out of 6,000 clients.
- Its advantage comes from a structure we can point to (step-shaped delinquency risk plus a delinquency × utilization interaction), not from vague "complexity."

**Logistic regression remains a defensible choice when explainability is the binding constraint.**
- It gives up about 3 points of AUC.
- In exchange, every prediction decomposes into additive feature contributions.
- Its top drivers match the forest's.

A bank could reasonably deploy RF for ranking accounts and use LR to generate the explanations, since the two models agree on what matters.
