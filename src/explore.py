"""Exploratory data analysis of the UCI 'Default of Credit Card Clients' dataset.

Reads the raw .xls, writes a clean CSV, prints summary tables, and saves figures
to figures/eda_*.png. Run from the project root:
    .venv/bin/python src/explore.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "default of credit card clients.xls"
CSV = ROOT / "data" / "credit_default.csv"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE = "#4C72B0", "#DD8452"
PAY = [f"PAY_{i}" for i in range(1, 7)]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAMT = [f"PAY_AMT{i}" for i in range(1, 7)]


def load():
    # The .xls has a two-row header (X1..X23 codes, then real names); use the real names.
    df = pd.read_excel(RAW, header=1)
    # PAY_0 is renamed PAY_1 so the repayment columns line up with BILL_AMT1 / PAY_AMT1.
    return df.rename(columns={"default payment next month": "DEFAULT", "PAY_0": "PAY_1"})


def section(title):
    print(f"\n{'=' * 8} {title} {'=' * 8}")


df = load()
df.to_csv(CSV, index=False)

section("Shape and integrity")
print("Rows, columns:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print("Duplicate IDs:", int(df["ID"].duplicated().sum()))
print("Duplicate rows (excluding ID):", int(df.drop(columns="ID").duplicated().sum()))

section("Target balance")
print(df["DEFAULT"].value_counts().rename({0: "no default", 1: "default"}))
print("Default rate:", round(df["DEFAULT"].mean(), 4))

section("Undocumented category codes")
for col, documented in [("EDUCATION", {1, 2, 3, 4}), ("MARRIAGE", {1, 2, 3})]:
    counts = df[col].value_counts().sort_index()
    bad = counts[~counts.index.isin(documented)]
    print(f"{col}: {counts.to_dict()}  -> undocumented rows: {int(bad.sum())} ({bad.to_dict()})")
print("PAY_1 codes:", df["PAY_1"].value_counts().sort_index().to_dict())

section("Numeric summary (NT$)")
print(df[["LIMIT_BAL", "AGE", "BILL_AMT1", "PAY_AMT1"]].describe().round(0))
print("Rows with any negative bill:", int((df[BILL] < 0).any(axis=1).sum()))
print("Rows with BILL_AMT1 > LIMIT_BAL (over limit):", int((df["BILL_AMT1"] > df["LIMIT_BAL"]).sum()))
print("Rows with all six bills = 0 (inactive):", int((df[BILL] == 0).all(axis=1).sum()))

section("Default rate by group")
print("By PAY_1:\n", df.groupby("PAY_1")["DEFAULT"].agg(rate="mean", n="count").round(3))
print("By SEX (1=male, 2=female):\n", df.groupby("SEX")["DEFAULT"].agg(rate="mean", n="count").round(3))
print("By EDUCATION:\n", df.groupby("EDUCATION")["DEFAULT"].agg(rate="mean", n="count").round(3))
age_bins = pd.cut(df["AGE"], [20, 25, 30, 35, 40, 50, 60, 80])
print("By AGE:\n", df.groupby(age_bins, observed=True)["DEFAULT"].agg(rate="mean", n="count").round(3))
lim_dec = pd.qcut(df["LIMIT_BAL"], 10, duplicates="drop")
print("By LIMIT_BAL decile:\n", df.groupby(lim_dec, observed=True)["DEFAULT"].agg(rate="mean", n="count").round(3))

section("Correlation with DEFAULT")
corr = df.drop(columns="ID").corr()["DEFAULT"].drop("DEFAULT")
print(corr.sort_values(key=abs, ascending=False).round(3))

section("Multicollinearity among monthly bills")
print(df[BILL].corr().round(2))

# ---------- Figures ----------
# 1. Default rate by most recent repayment status + credit limit by outcome
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
rate = df.groupby("PAY_1")["DEFAULT"].mean()
ax[0].bar(rate.index.astype(str), rate.values, color=BLUE)
ax[0].axhline(df["DEFAULT"].mean(), color="gray", ls="--", lw=1, label="overall rate (22.1%)")
ax[0].set(title="Default rate by Sept. 2005 repayment status", xlabel="PAY_1 (-2/-1/0 = no delay; k = k months late)", ylabel="Default rate")
ax[0].legend()
for label, grp in df.groupby("DEFAULT"):
    ax[1].hist(grp["LIMIT_BAL"] / 1000, bins=40, alpha=0.6, density=True,
               color=ORANGE if label else BLUE, label="default" if label else "no default")
ax[1].set(title="Credit limit by outcome", xlabel="LIMIT_BAL (thousand NT$)", ylabel="Density")
ax[1].legend()
fig.tight_layout()
fig.savefig(FIG / "eda_overview.png", dpi=120)

# 2. Demographic default rates
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
r = df.groupby(age_bins, observed=True)["DEFAULT"].mean()
ax[0].bar([str(i) for i in r.index], r.values, color=BLUE)
ax[0].set(title="By age band", ylabel="Default rate")
ax[0].tick_params(axis="x", rotation=45)
r = df.groupby(lim_dec, observed=True)["DEFAULT"].mean()
ax[1].bar(range(len(r)), r.values, color=BLUE)
ax[1].set(title="By credit-limit decile (1 = lowest)", xticks=range(len(r)), xticklabels=range(1, len(r) + 1))
edu = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4}).map({1: "grad school", 2: "university", 3: "high school", 4: "other"})
r = df.groupby(edu)["DEFAULT"].mean().reindex(["grad school", "university", "high school", "other"])
ax[2].bar(r.index, r.values, color=BLUE)
ax[2].set(title="By education (after recoding)")
fig.tight_layout()
fig.savefig(FIG / "eda_demographics.png", dpi=120)

# 3. Correlation heatmap of numeric features
num = df[["LIMIT_BAL", "AGE"] + PAY + BILL + PAMT + ["DEFAULT"]]
c = num.corr()
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(c)), c.columns, fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Feature correlation matrix")
fig.tight_layout()
fig.savefig(FIG / "eda_correlation.png", dpi=120)

# 4. Skew in money columns (why log/scaling matters for logistic regression)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(df["PAY_AMT1"], bins=60, color=BLUE)
ax[0].set(title="PAY_AMT1 raw (heavy right skew)", xlabel="NT$", yscale="log", ylabel="Count (log)")
ax[1].hist(np.log1p(df["PAY_AMT1"]), bins=60, color=BLUE)
ax[1].set(title="log(1 + PAY_AMT1)", xlabel="log NT$")
fig.tight_layout()
fig.savefig(FIG / "eda_skew.png", dpi=120)

print("\nSaved figures to", FIG)
