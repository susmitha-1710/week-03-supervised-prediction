# Week 03 — Supervised Prediction Comparison

## Project contents
- `supervised_prediction.py` — classification, regression, and boundary checks.
- `walkthrough_reproduction/` — separate walkthrough reproduction script.
- `outputs/` — generated CSV, TXT, and JSON results after execution.
- `screenshots/` — optional screenshots of your terminal or notebook run.

## Requirements
Python 3.9 or later.

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

Run from this folder:
```bash
python supervised_prediction.py
python walkthrough_reproduction/reproduce_walkthrough.py
```

## Data provenance and definitions
- Classification uses `sklearn.datasets.load_wine`, a built-in labeled teaching dataset from scikit-learn. The 13 numeric wine measurements are features; `target` is one of three wine classes.
- Regression uses 120 synthetic numeric rows generated in the script with a fixed random seed. `x` is the single input feature and `y = 2.5*x² + 1.7*x + 4 + noise` is the continuous target.
- No external patient, business, or production data is used.

## Method
### Classification
A 20% held-out test set is reserved first. The remaining 80% is split into training and validation subsets. Logistic Regression, KNN (5 neighbors), and RBF SVM are each placed in pipelines with median imputation and `StandardScaler`. Scaling is fitted only on the training data within each pipeline. The highest validation-accuracy model is refitted on all development data and evaluated once on the held-out test set.

### Regression
The same development/test split is used for the dummy mean regressor, linear regression, and a degree-2 polynomial-feature pipeline. Models are compared on the same validation subset using MAE, RMSE, and R². The lowest validation RMSE model is refitted on all development data and evaluated on the held-out test set.

## Why the outputs differ
Classification predicts a category (here, one of three wine classes). Regression estimates a continuous quantity, so its prediction is numeric. A category label and a numeric measurement answer different kinds of questions.

## Boundary checks and observations
The script checks empty input, a single value, zero, negative values, and duplicate values. Empty input is rejected with a clear `ValueError`; single, zero, negative, and duplicate numeric values are accepted by the small validation helper. See `outputs/boundary_tests.csv`.
The synthetic target has a quadratic pattern, so degree-2 polynomial regression should generally represent it better than a straight-line model. Actual measured results are recorded in `outputs/` after running the script.

## Walkthrough reproduction note
The task says to reuse the sample inputs/code from Sheet 3. Sheet 3 was not included with the materials supplied in this chat. The separate walkthrough script currently contains a clearly labeled five-row linear-regression example so the folder is runnable. To claim exact reproduction, replace its `SAMPLE_X` and `SAMPLE_Y` with the exact Sheet 3 sample inputs and reproduce its exact steps. Do not describe the illustrative example as the Sheet 3 data unless it matches.

## Limits
These are small teaching experiments. A good score on wine or synthetic data does not establish performance on an unrelated real-world deployment. The selected model can change with the split, random seed, and dataset. The synthetic regression pattern is deliberately simple.

## Reproducibility
The random seed is fixed at 42. The script writes actual outputs to `outputs/`. Keep those generated files in the repository and add screenshots if your instructor requires them.
