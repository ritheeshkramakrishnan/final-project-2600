# Predicting Credit Card Default from Payment History

**CSE 2600, Fall 2026.** Team: Ritheesh Ramakrishnan, Parth Patel, Daksh Goswami

## Table of Contents
1. [Home: problem statement and context](Home)
2. [Data: source, features, pre-processing, credibility](Data)
3. [Methods: logistic regression and random forest](Methods)
4. [Results: metrics, visualizations, model comparison](Results)
5. [Discussion: what worked, what to improve, future questions](Discussion)

Code: [`src/explore.py`](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/blob/main/src/explore.py) (exploration), [`src/model.py`](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/blob/main/src/model.py) (pre-processing and models), [`results/metrics.json`](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/blob/main/results/metrics.json) (every number on these pages).

---

## Problem Statement

> Given a credit card client's credit limit, demographics, and six months of billing and repayment history, can we predict whether they will default on next month's payment? And which behaviors drive that risk?

## Context and Motivation

A credit card is an unsecured loan. If a client stops paying, the bank has no collateral to recover. That makes the *timing* of a risk signal valuable. If a bank can flag a likely defaulter one billing cycle early, it has options that cost much less than a write-off:
- lower the credit limit before more debt piles up
- offer a payment plan
- move the account to collections sooner

Our data comes from Taiwan in 2005, which makes it a useful case study. Taiwanese banks had issued cards aggressively to under-qualified applicants, and by 2005–2006 the country was in a card-debt crisis with widespread delinquency. The dataset is a snapshot of what lending looks like when risk is poorly screened.

## Why This Is Interesting to a Researcher

- **It is a real, imbalanced classification problem.** Only 22.1% of clients default. A model that predicts "no default" for everyone is 77.9% accurate and useless. Evaluating models honestly means looking past accuracy, and we do (see [Results](Results)).
- **There is a real trade-off between interpretability and performance.** Regulators expect lenders to explain credit decisions. Logistic regression gives that explanation directly through its coefficients. Random forest is less transparent. We measure how much predictive performance the more flexible model actually buys.
- **Time-series structure is hidden in flat columns.** Each client has six monthly repayment statuses, bills, and payments. Whether a model can use the *pattern* (recent vs. old delays, rising balances) is a central question.

## Summary of Findings

- Random forest beat logistic regression on every metric. Test ROC-AUC was 0.778 vs. 0.750, and the bootstrap 95% CI for the gap is [0.020, 0.036], so it is not noise.
- At the chosen thresholds, random forest caught 761 of 1,327 test-set defaulters (57.3%) vs. 720 (54.3%) for logistic regression, while also raising 23 fewer false alarms.
- Both models agree on what matters most: **recent payment delays**. September repayment status, worst delay over the six months, and the number of late months dominate. Demographics (sex, education, marriage, age) add very little.
- Performance tops out around AUC 0.78 with these features. About 43% of defaulters still look like ordinary clients one month in advance. See [Discussion](Discussion) for what could close that gap.
