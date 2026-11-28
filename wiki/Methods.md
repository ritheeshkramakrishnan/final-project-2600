# Methods

[Home](Home) | [Data](Data) | **Methods** | [Results](Results) | [Discussion](Discussion)

Code for this page: [`src/model.py`](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/blob/main/src/model.py).

## Experimental Setup

- **Train/test split:** 80/20, *stratified* on `DEFAULT` so both sets keep the 22.1% default rate (24,000 train / 6,000 test). `random_state = 42` for reproducibility.
- **The test set is touched once.** We do all tuning, including choosing the decision threshold, with 5-fold stratified cross-validation on the training set. Otherwise the reported test scores would be optimistic.
- **Baseline:** a majority-class model that always predicts "no default." It scores 77.9% accuracy, 0% recall, and AUC 0.50. Any useful model has to beat it on the metrics below, not on accuracy.

## Evaluation Metrics and Why

| Metric | What it measures | Why we use it here |
|---|---|---|
| **ROC-AUC** (primary) | Probability that a random defaulter is ranked above a random non-defaulter | It doesn't depend on a threshold, and it isn't fooled by the 78/22 imbalance. |
| **PR-AUC** (average precision) | Area under the precision-recall curve | It focuses on the minority class. A random model scores the base rate, 0.22, not 0.5. |
| **Recall** | Share of actual defaulters the model flags | A missed defaulter is the expensive mistake for a bank. |
| **Precision** | Share of flagged clients who actually default | Too many false alarms annoy good customers and waste review time. |
| **F1** | Harmonic mean of precision and recall | Used to choose each model's decision threshold. |

**Threshold selection.** Both models output a probability. Instead of assuming 0.5, we picked the threshold that maximized F1 on *out-of-fold* training predictions (`cross_val_predict`), then applied it unchanged to the test set.

**Is the difference real?** We drew 1,000 bootstrap resamples of the test set and computed AUC(RF) − AUC(LR) on each one, which gives a 95% confidence interval for the gap.

## Method 1: Logistic Regression

**How it works.** Logistic regression models the log-odds of default as a weighted sum of the features:

$$\log\frac{P(\text{default})}{1 - P(\text{default})} = \beta_0 + \beta_1 x_1 + \dots + \beta_{31} x_{31}$$

Training finds the β that maximize the likelihood of the observed labels. An L2 penalty, controlled by C, shrinks the weights.

**Why it is a reasonable candidate.**
- **It is the industry standard.** Traditional credit scorecards are logistic regressions with binned inputs. If a more complex model can't beat it, the complexity isn't justified.
- **It is directly interpretable.** With standardized inputs, each β is the change in log-odds per one standard deviation of that feature. You can explain a denial to a regulator with it.
- **It fits the data well enough to be a fair test.** Several key relationships are close to monotonic. For example, default rate falls steadily across credit-limit deciles.

**Known limitation going in.** It can only represent effects that are additive in the log-odds. The [Data](Data) page shows a case where that assumption fails: utilization raises risk for clients who are current but not for clients already two or more months late. The model would need hand-built interaction terms to capture that.

**Configuration.**
- `StandardScaler` → `LogisticRegression(class_weight="balanced")`. Scaling is required, because otherwise the L2 penalty treats features on different scales unequally. Class weighting up-weights the minority class so the model doesn't settle on predicting "no default."
- C was tuned over {0.001, 0.01, 0.1, 1, 10} by 5-fold CV AUC. **Best: C = 0.01**, a fairly strong penalty. That makes sense given how correlated the six monthly bill columns are (r up to 0.95).

## Method 2: Random Forest

**How it works.**
- Each tree is grown on a bootstrap sample of the training data.
- At every split, the tree considers only a random subset of features and picks the split that best separates defaulters from non-defaulters (Gini impurity).
- The forest averages 300 such trees. Each tree overfits on its own, but averaging decorrelated trees reduces variance.

**Why it is a reasonable candidate.**
- **It handles thresholds natively.** Default risk jumps between `PAY_1 = 1` and `PAY_1 = 2`, rather than rising smoothly. A tree represents that with a single split on `PAY_1 ≥ 2`, with no need to assume a functional form.
- **It captures interactions automatically.** A tree that splits first on `PAY_1` and then on `UTIL_1` can learn the pattern from the Data page ("utilization matters only when the client isn't already badly late") without anyone specifying it.
- **It is robust to this data's messiness.** Correlated bill columns, skewed payments, and ordinal codes with odd values like −2 don't hurt tree splits.
- **It is a step up in flexibility without being a black box.** Permutation importance and partial dependence plots still let us explain what the model learned.

**Configuration.**
- `RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample")`.
- Grid-searched with 5-fold CV AUC over:
  - `max_depth` ∈ {8, 12, None}
  - `min_samples_leaf` ∈ {5, 20, 50}
  - `max_features` ∈ {"sqrt", 0.3}
- **Best: depth 12, min leaf 50, sqrt features.** The search chose the largest leaf size, meaning it preferred heavily regularized trees. The label is noisy enough that small leaves were fitting noise.

## Interpretability Tools

- **Logistic regression:** standardized coefficients.
- **Random forest:** *permutation importance* on the test set. This is the drop in test AUC when one feature's values are shuffled. We chose it over the built-in impurity importance because impurity importance is biased toward high-cardinality numeric features.
- **Partial dependence** of the random forest on (`PAY_1`, `UTIL_1`) jointly, to show the interaction the model learned.
- **Calibration curves** to check whether predicted probabilities can be read literally as default probabilities.
