# Discussion

[Home](Home) | [Data](Data) | [Methods](Methods) | [Results](Results) | **Discussion**

## What Went Well

- **We didn't let accuracy fool us.** Choosing ROC-AUC, PR-AUC, and recall from the start exposed the trap: logistic regression's 77.5% accuracy is below the 77.9% scored by a model that catches no defaulters at all.
- **The test set stayed clean.** Hyperparameters *and* decision thresholds were chosen with cross-validation on training data only. The small, consistent CV-to-test drop (about 0.01 AUC for both models) suggests the reported numbers are honest.
- **We could explain the model comparison.**
  - The bootstrap CI showed the RF advantage is real: +0.020 to +0.036 AUC.
  - Partial dependence and the raw-data utilization table pointed to a *specific* reason for it: the delinquency × utilization interaction.
- **The engineered features paid off.** `N_LATE` and `MAX_DELAY` became the LR's top two coefficients and RF's 2nd and 3rd most important features. `AVG_UTIL` and `UTIL_1` outranked every raw bill column except September's in the forest.
- **Data quirks were documented, not hidden.** We made an explicit, justified decision for each of the undocumented codes, the negative bills, and the duplicate rows (see [Data](Data)).

## What Could Be Improved (and How)

| Limitation | Why it matters | How to fix it |
|---|---|---|
| **Probabilities are mis-calibrated** (RF predicts 0.86 where the observed rate is 0.68) | A bank computing expected loss needs real probabilities | Fit isotonic or Platt calibration (`CalibratedClassifierCV`) on a validation fold. Or train without class weights and move the threshold instead. |
| **F1 treats a missed defaulter and a false alarm as equally bad** | In practice a missed default (lost balance) costs far more than a phone call to a good customer | Define a cost matrix, for example FN = 5 × FP, and pick the threshold that minimizes expected cost. |
| **LR coefficients are distorted by collinearity** (`PAY_2`–`PAY_4` get negative signs) | It undermines LR's main selling point, interpretability | Drop the redundant monthly columns in favor of the summary features, or use L1 (lasso) regularization to keep one of each correlated group. |
| **Only two model families** | Gradient boosting usually beats random forest on tabular data | Add XGBoost or `HistGradientBoostingClassifier` as a third candidate. |
| **The monthly sequence is flattened into columns** | Trends (is the balance rising? are delays getting worse?) are only partly captured by `N_LATE` and `MAX_DELAY` | Add slope features (a regression of bill on month index) or model the six months as a sequence. |
| **A single bank, a single year (2005)** | Patterns from a crisis period in Taiwan may not transfer to other markets or to normal economic conditions | Validate on a more recent public credit dataset before drawing general conclusions. |

## Fairness Note

`SEX`, `AGE`, and `MARRIAGE` were included as features to match the original dataset, and they contributed very little (all outside both models' top 12). In the U.S., however, the Equal Credit Opportunity Act prohibits using sex and marital status in credit decisions. A deployable version should:
- drop these features (we expect almost no loss in performance), and
- audit whether error rates differ across groups.

## Future Research Questions

1. **How early can default be predicted?** If we train using only April–June data, how much AUC is lost compared with using data through September? This measures how much warning time a bank really has.
2. **Who are the "invisible" defaulters?** The random forest missed 566 of 1,327 test-set defaulters (43%). Do they share a profile, for example clients with perfect payment histories and high utilization who default suddenly? If so, what extra data (income, other debts) would reveal them?
3. **Does the delinquency × utilization interaction hold elsewhere?** If it appears in other countries' credit data, it is a general feature of credit behavior and not a quirk of this dataset.
4. **What do interventions do?** Prediction alone doesn't reduce losses. A follow-up study would need data on what happens when banks act on these scores (lowering limits, offering payment plans).

## References

- Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473–2480.
- Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
