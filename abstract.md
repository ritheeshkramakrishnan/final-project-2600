# CSE 2600 Final Project Abstract

**Team:** Ritheesh Ramakrishnan, Parth Patel, Daksh Goswami
**Working title:** Predicting Credit Card Default from Six Months of Payment History

Credit card default is a direct loss for lenders, and the warning signs usually show up in a client's payment behavior before the default happens. Our problem statement: *given a client's credit limit, basic demographics, and six months of billing and repayment history, can we predict whether they will default on next month's payment, and which behaviors drive that risk?* We use the UCI Machine Learning Repository dataset "Default of Credit Card Clients" (Yeh & Lien, 2009; DOI 10.24432/C55S3H). It covers 30,000 real accounts from a Taiwanese bank between April and September 2005, during Taiwan's card-debt crisis, with 23 features and a binary default label. Our initial exploration found no missing values and a 22.1% default rate, which means a model that always predicts "no default" is 77.9% accurate while catching zero defaulters. The strongest single signal is the most recent repayment status: the default rate rises from 12.8% for clients who paid duly to 69.1% for clients two months behind. We also found undocumented category codes in EDUCATION (345 rows) and MARRIAGE (54 rows), plus repayment codes (−2, 0) that the documentation does not define. Each of these needs a documented pre-processing decision.

We will test two modeling techniques. **Logistic regression** is the interpretable baseline used in traditional credit scorecards: each coefficient maps to a change in the log-odds of default. **Random forest** can represent threshold effects and interactions that a linear model cannot. For example, in our exploration high credit utilization raises the default rate for clients who are current or one month late, but not for clients who are already two or more months late. Because the classes are imbalanced, we will compare the models with ROC-AUC, precision-recall AUC, recall, and F1 on a held-out stratified test set rather than accuracy.

**Planned division of work** (to be confirmed by the team):
- Parth: data cleaning and exploratory analysis
- Ritheesh: modeling and evaluation
- Daksh: wiki and presentation

All three members review every page and rehearse the presentation together.
