"""Pre-processing, model training, and evaluation for credit card default prediction.

Compares (1) logistic regression and (2) random forest, plus a majority-class
baseline. Writes metrics to results/ and figures to figures/model_*.png.
Run from the project root (after src/explore.py has created the CSV):
    .venv/bin/python src/model.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "credit_default.csv"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

SEED = 42
BLUE, ORANGE, GRAY = "#4C72B0", "#DD8452", "#8C8C8C"
PAY = [f"PAY_{i}" for i in range(1, 7)]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAMT = [f"PAY_AMT{i}" for i in range(1, 7)]


def signed_log(x):
    """log(1+|x|) that keeps the sign, so negative (overpaid) bills stay negative."""
    return np.sign(x) * np.log1p(np.abs(x))


def preprocess(df):
    """Return the feature matrix X and target y. Every step is explained in wiki/Data.md."""
    df = df.copy()
    # 1. Undocumented category codes -> the documented 'other' bucket.
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    # 2. Engineered features (domain-motivated).
    df["UTIL_1"] = df["BILL_AMT1"] / df["LIMIT_BAL"]                     # how close to the limit right now
    df["AVG_UTIL"] = df[BILL].mean(axis=1) / df["LIMIT_BAL"]             # typical utilization over 6 months
    owed = df[BILL].clip(lower=0).sum(axis=1)
    df["PAY_RATIO"] = (df[PAMT].sum(axis=1) / owed.replace(0, np.nan)).fillna(1).clip(upper=5)  # paid / billed
    df["N_LATE"] = (df[PAY] > 0).sum(axis=1)                              # months with any delay
    df["MAX_DELAY"] = df[PAY].max(axis=1)                                 # worst delay in 6 months

    # 3. Compress heavy-tailed money columns (matters for LR; trees are unaffected).
    for c in BILL:
        df[c] = signed_log(df[c])
    for c in PAMT + ["LIMIT_BAL"]:
        df[c] = np.log1p(df[c])

    # 4. Encode categoricals. SEX becomes a 0/1 flag; EDUCATION/MARRIAGE one-hot (drop one level).
    df["FEMALE"] = (df["SEX"] == 2).astype(int)
    df["EDUCATION"] = df["EDUCATION"].map({1: "grad", 2: "univ", 3: "highschool", 4: "other"})
    df["MARRIAGE"] = df["MARRIAGE"].map({1: "married", 2: "single", 3: "other"})
    df = pd.get_dummies(df, columns=["EDUCATION", "MARRIAGE"], drop_first=True, dtype=int)

    y = df.pop("DEFAULT")
    X = df.drop(columns=["ID", "SEX"]).astype(float)
    return X, y


def metrics_at(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    return {
        "threshold": round(float(thr), 3),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
    }


def best_f1_threshold(y_true, proba):
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.argmax(f1[:-1])])


def main():
    df = pd.read_csv(CSV)
    X, y = preprocess(df)
    print("Feature matrix:", X.shape, "| features:", list(X.columns))

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train {len(X_tr)} / test {len(X_te)}; default rate train {y_tr.mean():.3f}, test {y_te.mean():.3f}")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ---- Model 1: logistic regression (scaled, class-weighted, tuned on C) ----
    lr_search = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
        {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]},
        scoring="roc_auc", cv=cv, n_jobs=-1,
    ).fit(X_tr, y_tr)
    print("LR best params:", lr_search.best_params_, "CV AUC", round(lr_search.best_score_, 4))

    # ---- Model 2: random forest (class-weighted, tuned on depth / leaf size / features) ----
    rf_search = GridSearchCV(
        RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
        {"max_depth": [8, 12, None], "min_samples_leaf": [5, 20, 50], "max_features": ["sqrt", 0.3]},
        scoring="roc_auc", cv=cv, n_jobs=1,
    ).fit(X_tr, y_tr)
    print("RF best params:", rf_search.best_params_, "CV AUC", round(rf_search.best_score_, 4))

    models = {"Logistic Regression": lr_search.best_estimator_, "Random Forest": rf_search.best_estimator_}
    baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)

    # CV AUC spread for the chosen configurations (stability check)
    cv_spread = {}
    for name, search in [("Logistic Regression", lr_search), ("Random Forest", rf_search)]:
        i = search.best_index_
        cv_spread[name] = {"mean": round(search.cv_results_["mean_test_score"][i], 4),
                           "std": round(search.cv_results_["std_test_score"][i], 4)}

    # Pick each model's decision threshold on out-of-fold TRAINING predictions (never on test).
    thresholds = {}
    for name, m in models.items():
        oof = cross_val_predict(m, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        thresholds[name] = best_f1_threshold(y_tr, oof)

    proba = {name: m.predict_proba(X_te)[:, 1] for name, m in models.items()}
    results = {"baseline (always 'no default')": {
        "accuracy": round(accuracy_score(y_te, baseline.predict(X_te)), 4), "recall": 0.0, "f1": 0.0, "roc_auc": 0.5}}
    for name in models:
        results[name] = {"at_0.5": metrics_at(y_te, proba[name], 0.5),
                         "at_tuned": metrics_at(y_te, proba[name], thresholds[name]),
                         "cv_auc": cv_spread[name]}

    # Bootstrap the test set to see whether the AUC gap is bigger than sampling noise.
    rng = np.random.default_rng(SEED)
    diffs = []
    yv = y_te.to_numpy()
    for _ in range(1000):
        idx = rng.integers(0, len(yv), len(yv))
        if yv[idx].min() == yv[idx].max():
            continue
        diffs.append(roc_auc_score(yv[idx], proba["Random Forest"][idx]) -
                     roc_auc_score(yv[idx], proba["Logistic Regression"][idx]))
    diffs = np.array(diffs)
    results["auc_diff_rf_minus_lr"] = {"mean": round(diffs.mean(), 4),
                                      "ci95": [round(np.percentile(diffs, 2.5), 4), round(np.percentile(diffs, 97.5), 4)],
                                      "share_rf_better": round((diffs > 0).mean(), 3)}

    # Business framing: of the clients who actually default, how many are caught per 100 flagged?
    for name in models:
        order = np.argsort(-proba[name])
        top = yv[order[: int(0.2 * len(yv))]]
        results[name]["defaults_caught_in_top20pct"] = round(top.sum() / yv.sum(), 4)

    results["best_params"] = {"Logistic Regression": lr_search.best_params_, "Random Forest": rf_search.best_params_}
    results["split"] = {"train": len(X_tr), "test": len(X_te), "features": X.shape[1]}

    # Interpretability: standardized LR coefficients and RF permutation importance
    lr = models["Logistic Regression"].named_steps["logisticregression"]
    coefs = pd.Series(lr.coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
    perm = permutation_importance(models["Random Forest"], X_te, y_te, scoring="roc_auc",
                                  n_repeats=10, random_state=SEED, n_jobs=-1)
    perm_s = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)
    results["lr_top_coefficients"] = coefs.head(10).round(3).to_dict()
    results["rf_top_permutation_importance"] = perm_s.head(10).round(4).to_dict()

    (RES / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    # ---------- Figures ----------
    colors = {"Logistic Regression": BLUE, "Random Forest": ORANGE}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in models:
        fpr, tpr, _ = roc_curve(y_te, proba[name])
        ax[0].plot(fpr, tpr, color=colors[name], label=f"{name} (AUC {results[name]['at_0.5']['roc_auc']:.3f})")
        p, r, _ = precision_recall_curve(y_te, proba[name])
        ax[1].plot(r, p, color=colors[name], label=f"{name} (AP {results[name]['at_0.5']['pr_auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], color=GRAY, ls="--", label="random guess (AUC 0.5)")
    ax[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(y_te.mean(), color=GRAY, ls="--", label=f"base rate ({y_te.mean():.3f})")
    ax[1].set(title="Precision-recall curve (test set)", xlabel="Recall", ylabel="Precision")
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "model_roc_pr.png", dpi=120)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, name in zip(ax, models):
        thr = thresholds[name]
        cm = confusion_matrix(y_te, (proba[name] >= thr).astype(int))
        ConfusionMatrixDisplay(cm, display_labels=["no default", "default"]).plot(ax=a, colorbar=False, cmap="Blues")
        a.set_title(f"{name}\n(threshold {thr:.2f})")
    fig.tight_layout()
    fig.savefig(FIG / "model_confusion.png", dpi=120)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    top = coefs.head(12)[::-1]
    ax[0].barh(top.index, top.values, color=[ORANGE if v > 0 else BLUE for v in top.values])
    ax[0].set(title="Logistic regression: standardized coefficients\n(orange raises default odds)", xlabel="Coefficient")
    top = perm_s.head(12)[::-1]
    ax[1].barh(top.index, top.values, color=ORANGE)
    ax[1].set(title="Random forest: permutation importance\n(drop in test AUC when shuffled)", xlabel="AUC drop")
    fig.tight_layout()
    fig.savefig(FIG / "model_importance.png", dpi=120)

    # Interaction that a linear model cannot represent: delay x utilization
    fig, ax = plt.subplots(figsize=(6, 5))
    PartialDependenceDisplay.from_estimator(models["Random Forest"], X_te, [("PAY_1", "UTIL_1")],
                                            ax=ax, grid_resolution=20)
    ax.set_title("Random forest: partial dependence on PAY_1 x UTIL_1")
    fig.tight_layout()
    fig.savefig(FIG / "model_interaction.png", dpi=120)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name in models:
        frac, mean_pred = calibration_curve(y_te, proba[name], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", color=colors[name], label=name)
    ax.plot([0, 1], [0, 1], color=GRAY, ls="--", label="perfectly calibrated")
    ax.set(title="Calibration (test set)", xlabel="Predicted probability", ylabel="Observed default rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "model_calibration.png", dpi=120)
    print("Saved figures to", FIG)


if __name__ == "__main__":
    main()
