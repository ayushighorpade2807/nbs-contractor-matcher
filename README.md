# 🔧 NBS Contractor Matcher

[![CI](https://github.com/<your-username>/nbs-contractor-matcher/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/nbs-contractor-matcher/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Find the right contractor for a job **and** see how likely each one is to accept it.

You give the job's required skills, location and job type. The app ranks contractors by
**predicted chance of accepting × share of required skills covered** and flags the ones
the model expects to turn the job down.

> **Synthetic data.** No real contractor or acceptance data was available, so the contractor
> directory and the accept/reject labels are generated (see [`data.py`](src/contractor_matcher/data.py)).
> All metrics below describe performance on that synthetic data, not real-world accuracy.

---

## Features

- **Acceptance model**: Logistic Regression, Random Forest and Gradient Boosting compared with grouped cross-validation, plus a baseline.
- **No leakage**: train/test split **by contractor**, so the test set has only contractors the model has never seen.
- **Honest metrics**: ROC-AUC, balanced accuracy, recall on rejections, Brier score and calibration, compared against an "always accept" baseline.
- **Forgiving input**: synonyms and typos are corrected (`electrician` → `electrical`, `plumbng` → `plumbing`), and bad input gets a clear message.
- **Web app** built with Gradio: search tab, model card and contractor directory.
- **Tested**: 17 pytest tests, plus ruff linting and GitHub Actions CI.

## Quick start

```bash
git clone https://github.com/<your-username>/nbs-contractor-matcher.git
cd nbs-contractor-matcher
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py      # trains the model and writes ./artifacts (about 10 seconds)
python app.py        # opens http://127.0.0.1:7860
```

`python app.py --share` gives a temporary public link. If you skip `train.py`, the app trains a model on first start.

For development (tests, linting, notebook):

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## Project structure

```
nbs-contractor-matcher/
├── app.py                        # Gradio web app
├── train.py                      # trains, evaluates, saves to ./artifacts
├── src/contractor_matcher/
│   ├── config.py                 # skills, locations, job types, feature list
│   ├── skills.py                 # cleaning, synonyms, spelling correction
│   ├── data.py                   # synthetic directory, features, labelled offers
│   ├── model.py                  # model comparison, threshold, metrics, save/load
│   └── ranking.py                # shortlist and rank contractors for one job
├── notebooks/
│   └── NBS_Contractor_Matcher.ipynb   # walkthrough: EDA → model → ranking
├── tests/                        # pytest suite
├── docs/                         # figures used in this README
├── artifacts/metrics.json        # latest evaluation report
└── .github/workflows/ci.yml      # lint + tests + training on every push
```

## How it works

**Features** for each (job, contractor) pair:

| Feature | Meaning |
|---|---|
| `skill_overlap` | share of the job's required skills the contractor has |
| `same_location` | contractor is based in the job's town |
| `jobtype_match` | contractor handles this type of job |
| `is_emergency` | the job is an emergency |
| `rating` | contractor rating (2.5–5) |
| `available` | contractor currently available |

**Training pipeline** ([`model.py`](src/contractor_matcher/model.py)):

1. Generate 300 contractors and 6,000 labelled job offers (84% accepted).
2. Hold out 20% of **contractors** as the test set (`GroupShuffleSplit`).
3. Compare three models with 5-fold `GroupKFold` on the training contractors.
4. Keep the **simplest** model within one standard deviation of the best CV score.
5. Tune the decision threshold for balanced accuracy on out-of-fold training predictions. The test set is never used for tuning.
6. Evaluate once on the test set, then refit on all data for the app.

![EDA](docs/eda.png)

## Results

Test set = 60 contractors the model never saw (1,147 job offers).

| Model | ROC-AUC | Balanced accuracy | Recall on rejections | F1 (accept) | Brier ↓ |
|---|---|---|---|---|---|
| **Logistic Regression (chosen)** | 0.822 | 0.740 | **0.815** | 0.783 | 0.097 |
| Random Forest | 0.828 | 0.750 | 0.786 | 0.815 | 0.094 |
| Gradient Boosting | 0.830 | 0.756 | 0.769 | 0.832 | 0.095 |
| Baseline (always "accept") | 0.500 | 0.500 | 0.000 | 0.918 | 0.151 |

- The baseline has the **highest F1** but catches **no** rejections, which is why F1 isn't the headline metric.
- In 5-fold CV the three models score 0.826–0.833 ROC-AUC (± 0.014–0.020), so the simplest one is kept.
- At the tuned threshold (0.88), the chosen model catches 141 of 173 rejections and 647 of 974 acceptances.

![Calibration](docs/calibration.png)

The model's predicted chances are slightly **conservative**: offers given a ~50% chance were accepted 54% of the time,
~80% → 85%. Predictions above 90% are close to the real rate.

## Using the package directly

```python
from contractor_matcher import train_and_evaluate, rank_contractors

result = train_and_evaluate(verbose=False)
table, messages = rank_contractors(result.model, result.contractors,
                                   "plumber, tiling", "Cork", "repair",
                                   top_k=5, threshold=result.threshold)
print(messages)   # ["Read 'plumber' as 'plumbing'."]
print(table)
```

## Changes from the first version

| Problem in v1 | Fix |
|---|---|
| F1 0.93 looked strong, but always predicting "accept" scored 0.92; only 27% of rejections were caught | Compared against a baseline; headline metrics are ROC-AUC, balanced accuracy and recall on rejections |
| Random row split: 87% of test rows came from contractors also in training | Split by contractor (`GroupShuffleSplit`, `GroupKFold`) |
| Labels came from a plain logistic formula, so Logistic Regression was bound to win | Hidden behaviour has non-linear effects (top-rating bonus, unavailable contractors refuse emergencies) |
| One train/test split picked the model | 5-fold grouped CV and the one-standard-deviation rule |
| Default 0.5 threshold on imbalanced data | Threshold tuned for balanced accuracy on out-of-fold training predictions |
| App ranked by skill match only, so unavailable contractors made the top 5 | Rank = chance of accepting × skills covered; unavailable contractors hidden by default |
| Empty input still returned results; typos matched nothing | Input validation, dropdowns, synonym and spelling correction |
| Tkinter window blocked the notebook kernel | Gradio web app |
| Everything in one notebook, retrained on every run, no tests | Python package, `train.py` saves the model, the app loads it, pytest + CI |

## Limitations and next steps

- **Synthetic labels**: the model learns the rules used to generate the data. Real acceptance history is the most important next step.
- Only six features; no distance between towns (same location is yes/no).
- Ratings and availability are a snapshot, not tracked over time.
- Ideas: real data, travel distance, contractor workload, recalibration (e.g. isotonic), deployment to Hugging Face Spaces.

## License

[MIT](LICENSE)
