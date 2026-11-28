# Data

[Home](Home) | **Data** | [Methods](Methods) | [Results](Results) | [Discussion](Discussion)

Code for this page: [`src/explore.py`](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/blob/main/src/explore.py). Full printed output: [`results/eda_output.txt`](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/blob/main/results/eda_output.txt).

## Source

- **Dataset:** "Default of Credit Card Clients," UCI Machine Learning Repository, ID 350. DOI [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). License: CC BY 4.0.
- **Original study:** Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications, 36*(2), 2473–2480.
- **Scope:** 30,000 clients of one Taiwanese bank, observed monthly from April to September 2005. The target is whether the client defaulted on the **October 2005** payment.

## Why the Data Is Relevant and Believable

- **Real records, not simulated.** The data comes from an actual bank's portfolio, released by the authors of a peer-reviewed paper. It is one of the most widely used benchmark datasets for credit-risk modeling.
- **The patterns match how credit actually behaves.**
  - Default rate falls steadily as credit limit rises, from 35.8% in the lowest limit decile to 11.9% in the highest. Banks give higher limits to clients they already judged safer, so that is what we expect to see.
  - Clients whose September status was −2 (which we read as "no balance") have a median September bill of only NT$1,179. Clients with status 0 (revolving credit) have a median bill of NT$49,605. That supports our reading of the undocumented codes (below).
  - Monthly bills are highly correlated with each other (r = 0.80–0.95), as expected for balances that carry over from month to month.
- **It answers the question directly.** The features are exactly what a card issuer sees about a customer each month, and the label is the outcome the issuer cares about.

## Features

| Group | Columns | Type | Description |
|---|---|---|---|
| Credit | `LIMIT_BAL` | numeric | Credit limit in NT$, covering the client and any supplementary cards (10,000 to 1,000,000) |
| Demographics | `SEX` | binary | 1 = male, 2 = female |
| | `EDUCATION` | categorical | 1 = graduate school, 2 = university, 3 = high school, 4 = other |
| | `MARRIAGE` | categorical | 1 = married, 2 = single, 3 = other |
| | `AGE` | numeric | Years (21 to 79) |
| Repayment status | `PAY_1` … `PAY_6` | ordinal | Status in Sept (1) back to April (6). −1 = paid duly; 1–8 = payment delayed that many months |
| Bill amount | `BILL_AMT1` … `BILL_AMT6` | numeric | Statement balance, Sept back to April (NT$) |
| Payment amount | `PAY_AMT1` … `PAY_AMT6` | numeric | Amount paid, Sept back to April (NT$) |
| **Target** | `DEFAULT` | binary | 1 = defaulted on the October 2005 payment |

The raw file calls the September status `PAY_0`. We renamed it `PAY_1` so its index lines up with `BILL_AMT1` and `PAY_AMT1`.

## Exploratory Findings

**Class balance.** 23,364 clients did not default and 6,636 did (22.1%). This imbalance shapes every evaluation choice on the [Methods](Methods) page.

**Recent repayment status is the strongest signal.**

| `PAY_1` (Sept status) | −2 | −1 | 0 | 1 | 2 | 3+ |
|---|---|---|---|---|---|---|
| Default rate | 13.2% | 16.8% | 12.8% | 33.9% | 69.1% | 71.9% |
| Clients | 2,759 | 5,686 | 14,737 | 3,688 | 2,667 | 463 |

Two things stand out:
- The relationship is not linear. The three "not late" codes (−2, −1, 0) all sit near 13–17%, then the rate jumps at one and two months late.
- Correlation with `DEFAULT` falls steadily the further back the month is: 0.33 for September, 0.26, 0.24, 0.22, 0.20, and 0.19 for April. Recent behavior matters more.

![Default rate by repayment status and credit limit](https://raw.githubusercontent.com/ritheeshkramakrishnan/cse2600-credit-default/main/figures/eda_overview.png)

**Demographics matter much less.**
- Men default slightly more than women (24.2% vs. 20.8%).
- Default rate is U-shaped in age: 26.7% for ages 21–25, a low of 19.4% for ages 31–35, and back up to 26.8% for ages 60 and over.
- Every demographic variable has |r| < 0.05 with `DEFAULT`.

![Default rate by demographic group](https://raw.githubusercontent.com/ritheeshkramakrishnan/cse2600-credit-default/main/figures/eda_demographics.png)

**Bill amounts barely correlate with default on their own (|r| ≤ 0.02).** They matter *relative to the credit limit*, which motivated the utilization features below. Among clients who were current in September (`PAY_1 = 0`), the default rate is 9.9% for those using less than half their limit and 15.7% for those using 80% or more. Among clients already two or more months late, utilization makes no difference (70.5% vs. 66.0%). A linear model cannot represent this kind of interaction by itself.

![Correlation matrix](https://raw.githubusercontent.com/ritheeshkramakrishnan/cse2600-credit-default/main/figures/eda_correlation.png)

## Data Quality Issues and Pre-processing

Every step below is implemented in `preprocess()` in [`src/model.py`](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/blob/main/src/model.py).

| # | Issue found | Evidence | Decision |
|---|---|---|---|
| 1 | Undocumented `EDUCATION` codes 0, 5, 6 | 345 rows (1.2%) | Merged into 4 ("other"). The groups are too small to model separately, and all three have below-average default rates (0%, 6.4%, 15.7%), as code 4 does (5.7%). |
| 2 | Undocumented `MARRIAGE` code 0 | 54 rows | Merged into 3 ("other"). |
| 3 | `PAY_*` codes −2 and 0 are not in the documentation (only −1 and 1–9 are listed) | 2,759 and 14,737 rows in September | Kept as ordinal values. The bill amounts support reading −2 as "no balance / no consumption" and 0 as "revolving credit, minimum paid." Both are below 1 ("one month late"), so the order is still meaningful. |
| 4 | Negative bill amounts | 1,930 clients have at least one | Kept. A negative bill means the client overpaid, which is a real state. We used a *signed* log transform so these stay negative. |
| 5 | Heavy right skew in money columns | `PAY_AMT1`: median NT$2,100, max NT$873,552 | `log(1 + x)` for payments and limit; signed log for bills. This keeps extreme values from dominating logistic regression. Trees are unaffected by it. |
| 6 | Categorical codes are not ordered quantities | — | `EDUCATION` and `MARRIAGE` one-hot encoded (one level dropped); `SEX` turned into a 0/1 `FEMALE` flag. |
| 7 | 35 duplicate rows (excluding ID) | All have different IDs | Kept. These are distinct clients with identical, mostly inactive histories, not data-entry duplicates. |

There are **no missing values** in the raw data. (We checked: 0 nulls across all 25 columns.)

![Skew before and after log transform](https://raw.githubusercontent.com/ritheeshkramakrishnan/cse2600-credit-default/main/figures/eda_skew.png)

### Engineered Features

Each feature encodes a specific idea about credit risk:

| Feature | Formula | Rationale |
|---|---|---|
| `UTIL_1` | `BILL_AMT1 / LIMIT_BAL` | How close the client is to the limit right now. A NT$50,000 bill means something different on a NT$60,000 limit than on a NT$500,000 one. |
| `AVG_UTIL` | mean(`BILL_AMT1..6`) / `LIMIT_BAL` | Typical utilization over six months, which is less noisy than a single month. |
| `PAY_RATIO` | sum of payments / sum of positive bills, capped at 5 | Whether the client pays down balances or only makes minimum payments. |
| `N_LATE` | number of months with `PAY_i > 0` | Repeated lateness vs. a one-time slip. 33.6% of clients were late at least once. |
| `MAX_DELAY` | max(`PAY_1..6`) | Worst delinquency in the window. |

The final feature matrix has **30,000 rows × 31 features**.
