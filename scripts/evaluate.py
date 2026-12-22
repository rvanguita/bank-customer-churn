"""Measures the three tuned models on rows they were not trained on.

    python scripts/evaluate.py

The model is chosen by the mean ROC AUC of a stratified cross-validation on the training rows.
The test rows are measured once per model, after that choice. Results go to `results/metrics.json`.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import ClassifierMetricsEvaluator  # noqa: E402
from src.modeling.churn import FEATURE_NAMES, RAW_COLUMNS, SEED, TARGET, V2_PARAMS, build_v2_models  # noqa: E402

DATA = ROOT / "data" / "Customer-Churn-Records.csv"
TEST_SIZE = 0.2
N_SPLITS = 5
LIBRARIES = ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost"]


def cross_validate(model, X, y) -> dict:
    folds = pd.DataFrame(ClassifierMetricsEvaluator(clone(model)).measure_folds(X, y, n_splits=N_SPLITS)[0])
    return {
        metric: {
            "mean": round(float(folds[metric].mean()), 6),
            "std": round(float(folds[metric].std(ddof=1)), 6),
            "folds": [round(float(value), 6) for value in folds[metric]],
        }
        for metric in folds.columns
    }


def measure_test(model, X_train, y_train, X_test, y_test) -> dict:
    metrics, _, _, y_pred, _ = ClassifierMetricsEvaluator(clone(model)).evaluate_fit(X_train, y_train, X_test, y_test)
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(y_test, y_pred).ravel())
    return {
        **metrics,
        "recall_churned": round(float(recall_score(y_test, y_pred)), 6),
        "precision_churned": round(float(precision_score(y_test, y_pred)), 6),
        "confusion_matrix": {
            "true_negatives": tn, "false_positives": fp, "false_negatives": fn, "true_positives": tp,
        },
    }


def measure_times(models, X_train, y_train, X_test, fit_repeats: int, predict_repeats: int) -> dict:
    """Median seconds to fit and to predict, preparation included.

    The models take turns, so a slow moment of the machine is shared by all of them, and the
    first round is a warm-up that is thrown away.
    """
    fit_times = {name: [] for name in models}
    predict_times = {name: [] for name in models}
    fitted = {}

    for repeat in range(fit_repeats + 1):
        for name, model in models.items():
            fitted[name] = clone(model)
            start = time.perf_counter()
            fitted[name].fit(X_train, y_train)
            if repeat:
                fit_times[name].append(time.perf_counter() - start)

    for repeat in range(predict_repeats + 1):
        for name, model in fitted.items():
            start = time.perf_counter()
            model.predict_proba(X_test)
            if repeat:
                predict_times[name].append(time.perf_counter() - start)

    def summary(times):
        return {
            "median": round(statistics.median(times), 6),
            "min": round(min(times), 6),
            "max": round(max(times), 6),
        }

    return {
        name: {"fit_seconds": summary(fit_times[name]), "predict_seconds": summary(predict_times[name])}
        for name in models
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fit-repeats", type=int, default=7)
    parser.add_argument("--predict-repeats", type=int, default=31)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "metrics.json")
    args = parser.parse_args()

    df = pd.read_csv(DATA)
    X_train, X_test, y_train, y_test = train_test_split(
        df[RAW_COLUMNS], df[TARGET].to_numpy(), test_size=TEST_SIZE, random_state=SEED
    )
    models = build_v2_models(args.threads)

    cross_validation = {name: cross_validate(model, X_train, y_train) for name, model in models.items()}
    selected = max(cross_validation, key=lambda name: cross_validation[name]["roc_auc"]["mean"])

    test = {name: measure_test(model, X_train, y_train, X_test, y_test) for name, model in models.items()}
    times = measure_times(models, X_train, y_train, X_test, args.fit_repeats, args.predict_repeats)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in LIBRARIES},
        "seed": SEED,
        "data": {
            "file": DATA.relative_to(ROOT).as_posix(),
            "rows": len(df),
            "train_rows": len(y_train),
            "train_positives": int(y_train.sum()),
            "test_rows": len(y_test),
            "test_positives": int(y_test.sum()),
            "test_size": TEST_SIZE,
            "stratified_split": False,
            "features": FEATURE_NAMES,
        },
        "cross_validation": {
            "strategy": "StratifiedKFold on the training rows, preparation refitted in every fold",
            "n_splits": N_SPLITS,
            "std": "sample standard deviation of the folds (ddof=1)",
            "models": cross_validation,
        },
        "selection": {"criterion": "highest mean cross-validation ROC AUC", "selected_model": selected},
        "test": {
            "strategy": "fitted on the training rows, measured on the test rows",
            "decision_threshold": 0.5,
            "models": test,
        },
        "timing": {
            "scope": "whole pipeline, preparation included: fit on the training rows, predict_proba on the test rows",
            "threads": args.threads,
            "fit_repeats": args.fit_repeats,
            "predict_repeats": args.predict_repeats,
            "models": times,
        },
        "hyperparameters": {
            "source": "earlier Optuna search that cross-validated on all 10,000 rows, test rows included",
            "models": V2_PARAMS,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for name in models:
        roc_auc = cross_validation[name]["roc_auc"]
        print(
            f"{name}: CV ROC AUC {roc_auc['mean']:.4f} ± {roc_auc['std']:.4f}, "
            f"test ROC AUC {test[name]['roc_auc']:.4f}, fit {times[name]['fit_seconds']['median']:.2f} s"
        )
    print(f"Selected by cross-validation: {selected}")


if __name__ == "__main__":
    main()
