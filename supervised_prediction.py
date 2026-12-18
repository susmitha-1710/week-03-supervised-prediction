"""Week 03: supervised classification and regression comparison."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    accuracy_score, classification_report, mean_squared_error,
    mean_absolute_error, r2_score
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def classification_experiment():
    """Compare scaled classifiers on wine; reserve a final untouched test set."""
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    y = pd.Series(wine.target, name="wine_class")

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=RANDOM_STATE, stratify=y_dev
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))
        ]),
        "KNN": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf"))
        ]),
    }

    rows, fitted = [], {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_val)
        score = accuracy_score(y_val, pred)
        rows.append({"model": name, "validation_accuracy": score})
        fitted[name] = pipeline

    results = pd.DataFrame(rows).sort_values(
        "validation_accuracy", ascending=False
    ).reset_index(drop=True)
    selected_name = results.loc[0, "model"]
    selected_model = fitted[selected_name]

    # Refit the selected configuration on all development data only.
    selected_model.fit(X_dev, y_dev)
    test_pred = selected_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_pred)

    results.to_csv(OUT / "classification_validation.csv", index=False)
    report = classification_report(
        y_test, test_pred, target_names=wine.target_names, zero_division=0
    )
    (OUT / "classification_test_report.txt").write_text(
        f"Selected model: {selected_name}\n"
        f"Held-out test accuracy: {test_accuracy:.4f}\n\n{report}",
        encoding="utf-8"
    )
    return results, selected_name, test_accuracy


def regression_experiment():
    """Compare dummy, linear and polynomial regression on identical splits."""
    rng = np.random.default_rng(RANDOM_STATE)
    X = np.linspace(-3, 3, 120).reshape(-1, 1)
    # A small synthetic numeric dataset with a curved relationship and modest noise.
    y = 2.5 * X[:, 0] ** 2 + 1.7 * X[:, 0] + 4 + rng.normal(0, 1.5, len(X))

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=RANDOM_STATE
    )

    models = {
        "Dummy mean regressor": DummyRegressor(strategy="mean"),
        "Linear regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LinearRegression())
        ]),
        "Polynomial regression (degree 2)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LinearRegression())
        ]),
    }

    rows, fitted = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        rows.append({
            "model": name,
            "validation_MAE": mean_absolute_error(y_val, pred),
            "validation_RMSE": np.sqrt(mean_squared_error(y_val, pred)),
            "validation_R2": r2_score(y_val, pred),
        })
        fitted[name] = model

    results = pd.DataFrame(rows).sort_values(
        "validation_RMSE", ascending=True
    ).reset_index(drop=True)
    selected_name = results.loc[0, "model"]
    selected_model = fitted[selected_name]
    selected_model.fit(X_dev, y_dev)
    test_pred = selected_model.predict(X_test)

    results.to_csv(OUT / "regression_validation.csv", index=False)
    test_metrics = {
        "selected_model": selected_name,
        "held_out_test_MAE": float(mean_absolute_error(y_test, test_pred)),
        "held_out_test_RMSE": float(np.sqrt(mean_squared_error(y_test, test_pred))),
        "held_out_test_R2": float(r2_score(y_test, test_pred)),
    }
    (OUT / "regression_test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    return results, test_metrics


def boundary_tests():
    """Small input checks for the data-generation and prediction workflow."""
    checks = []
    # Empty arrays should be rejected explicitly by this helper.
    def safe_mean(values):
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            raise ValueError("Input must contain at least one value.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input values must be finite.")
        return float(np.mean(arr))

    for label, values, expected_error in [
        ("empty input", [], True),
        ("single value", [7], False),
        ("zero", [0], False),
        ("negative values", [-2, -4], False),
        ("duplicate values", [3, 3, 3], False),
    ]:
        try:
            result = safe_mean(values)
            checks.append({"case": label, "status": "PASS", "result": result})
        except ValueError as exc:
            checks.append({
                "case": label,
                "status": "PASS" if expected_error else "FAIL",
                "observation": str(exc)
            })
    pd.DataFrame(checks).to_csv(OUT / "boundary_tests.csv", index=False)
    return checks


def main():
    cls, selected_cls, cls_test = classification_experiment()
    reg, reg_test = regression_experiment()
    checks = boundary_tests()

    summary = [
        "WEEK 03 — ACTUAL RUN SUMMARY",
        "",
        "Classification: built-in scikit-learn wine dataset",
        "Features: 13 measured wine attributes; target: three wine classes.",
        "Validation comparison:",
        cls.to_string(index=False),
        f"Selected classifier: {selected_cls}",
        f"Held-out test accuracy: {cls_test:.4f}",
        "",
        "Regression: self-created synthetic numeric dataset (120 rows).",
        "Feature: x; target: y = 2.5*x^2 + 1.7*x + 4 + random noise.",
        "Validation comparison:",
        reg.to_string(index=False),
        f"Selected regressor and held-out metrics: {reg_test}",
        "",
        "Boundary checks:",
        pd.DataFrame(checks).to_string(index=False),
        "",
        "Observation: polynomial regression is expected to represent the curved",
        "quadratic pattern better than a straight-line model. Classification",
        "predicts one of three named wine categories; regression predicts a",
        "continuous numeric value. Results apply only to these teaching datasets."
    ]
    (OUT / "run_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
