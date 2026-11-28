# Predicting Credit Card Default from Payment History

CSE 2600 final project (mock draft). Team: Ritheesh Ramakrishnan, Parth Patel, Daksh Goswami.

The full write-up is in the [project wiki](https://github.com/ritheeshkramakrishnan/cse2600-credit-default/wiki). The source pages are in [`wiki/`](wiki/).

## Result in One Line
Random forest (test ROC-AUC **0.778**) beat logistic regression (**0.750**). The bootstrap 95% CI for the gap is [0.020, 0.036]. Recent payment delinquency drives both models.

## Repository Layout
| Path | Contents |
|---|---|
| [`abstract.md`](abstract.md) | Deliverable 1: abstract (problem, data, two methods, team) |
| [`src/explore.py`](src/explore.py) | Exploratory analysis; writes `data/credit_default.csv` and `figures/eda_*.png` |
| [`src/model.py`](src/model.py) | Pre-processing, logistic regression + random forest, evaluation; writes `results/metrics.json` and `figures/model_*.png` |
| [`results/`](results/) | Metrics JSON and full console output of both scripts |
| [`figures/`](figures/) | All plots used in the wiki and slides |
| [`wiki/`](wiki/) | Deliverable 3: Home, Data, Methods, Results, Discussion pages + sidebar |
| [`self_evaluation_template.md`](self_evaluation_template.md) | Deliverable 4 outline (each member writes their own) |
| `data/raw/` | Original UCI file |

## Data Source
Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (CC BY 4.0). Paper: Yeh & Lien (2009), *Expert Systems with Applications* 36(2), 2473–2480.

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/explore.py
.venv/bin/python src/model.py   # about 2-3 minutes (grid search)
```
Random seed 42 throughout, so the numbers in the wiki should reproduce exactly.

## Publishing the Wiki
1. Create the public repo `cse2600-credit-default` on GitHub and push this folder.
2. On GitHub, open the **Wiki** tab and create the first page. This initializes the wiki repo.
3. `git clone https://github.com/ritheeshkramakrishnan/cse2600-credit-default.wiki.git`, copy `wiki/*.md` into it, then commit and push.

Images in the wiki load from `raw.githubusercontent.com/.../main/figures/`, so they appear once the main repo is pushed.
