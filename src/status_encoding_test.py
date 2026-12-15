"""Test a split encoding of the repayment status columns (PAY_1..PAY_6) for logistic regression.

The raw codes mix categories (-2 no use, -1 paid in full, 0 minimum paid) with month
counts (1-9 months late) on one number line. This script compares the main pipeline's
raw encoding with a split encoding:
    PAY_i_late  = max(code, 0)       months late, 0 if current
    PAY_i_nouse = 1 if code == -2    no consumption
    PAY_i_full  = 1 if code == -1    paid in full   (code 0 is the baseline)
Everything else (80/20 split, seed 42, class weighting, C grid, F1 cutoff from
out-of-fold training predictions) matches src/model.py. Results are on the wiki
Results page, "Fixing the Repayment-Status Encoding".

Run from the project root:  .venv/bin/python src/status_encoding_test.py
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import CSV, PAY, SEED, best_f1_threshold, metrics_at, preprocess


def split_status(X):
    S = X.copy()
    for p in PAY:
        S[p + "_late"] = S[p].clip(lower=0)
        S[p + "_nouse"] = (S[p] == -2).astype(float)
        S[p + "_full"] = (S[p] == -1).astype(float)
        S = S.drop(columns=p)
    S["MAX_DELAY"] = S["MAX_DELAY"].clip(lower=0)
    return S


def evaluate(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
        {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]},
        scoring="roc_auc", cv=cv, n_jobs=-1,
    ).fit(X_tr, y_tr)
    model = search.best_estimator_
    oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    result = metrics_at(y_te, model.predict_proba(X_te)[:, 1], best_f1_threshold(y_tr, oof))
    result["cv_auc"] = round(float(search.best_score_), 4)
    result["n_inputs"] = X.shape[1]
    return result


def main():
    X, y = preprocess(pd.read_csv(CSV))
    for name, features in [("raw codes", X), ("split encoding", split_status(X))]:
        print(f"{name:>15}:", evaluate(features, y))
    # Expected (Dec 2026 run): raw test AUC 0.7504, split test AUC 0.7665


if __name__ == "__main__":
    main()
