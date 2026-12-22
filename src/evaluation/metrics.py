import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from typing import Dict, List, Tuple, Union

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, matthews_corrcoef,
    cohen_kappa_score, brier_score_loss
)
from sklearn.preprocessing import label_binarize


class ClassifierMetricsEvaluator:
    def __init__(self, model):
        self.model = model

    def _validate_inputs(self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray]) -> Tuple[pd.DataFrame, np.ndarray]:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        return X, np.asarray(y).ravel()


    def _compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
        n_classes = y_proba.shape[1] if y_proba.ndim > 1 else 1
        is_multiclass = n_classes > 2

        results = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
            "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        }

        if is_multiclass:
            y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))
            brier = np.mean([
                brier_score_loss(y_true_bin[:, i], y_proba[:, i])
                for i in range(n_classes)
            ])
        else:
            y_proba_bin = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            brier = brier_score_loss(y_true, y_proba_bin)

        results["brier_score"] = float(brier)
        results["log_loss"] = float(log_loss(y_true, y_proba))

        try:
            if is_multiclass:
                results["roc_auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
            else:
                results["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1] if y_proba.ndim > 1 else y_proba))
        except Exception:
            results["roc_auc"] = float("nan")

        return results
    
    
    def evaluate_fit(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        X_test: Union[pd.DataFrame, np.ndarray],
        y_test: Union[pd.Series, np.ndarray],
        predict_proba: bool = True
    ):
        """Fits the model on the training rows and measures it on the test rows only."""
        X_train, y_train = self._validate_inputs(X_train, y_train)
        X_test, y_test = self._validate_inputs(X_test, y_test)

        y_pred, y_proba = self._fit_predict(X_train, y_train, X_test, len(np.unique(y_train)), predict_proba)

        metrics = self._compute_metrics(y_test, y_pred, y_proba)
        final_metrics = {k: round(v, 6) for k, v in metrics.items() if not np.isnan(v)}
        return final_metrics, X_test, y_test, y_pred, y_proba


    def _fit_predict(self, X_train, y_train, X_test, n_classes: int, predict_proba: bool):
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)

        if predict_proba and hasattr(self.model, "predict_proba"):
            y_proba = self.model.predict_proba(X_test)
        else:
            y_proba = np.zeros((len(X_test), n_classes), dtype=float)

        return y_pred, y_proba


    def measure_folds(self, X: pd.DataFrame, y: np.ndarray, n_splits: int = 5, predict_proba: bool = True):
        """Refits the model in each stratified fold and measures it on the part left out.

        Returns one dictionary of metrics per fold, then the held-out rows, labels,
        predictions and probabilities, each as a list with one entry per fold.
        """
        X, y = self._validate_inputs(X, y)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        n_classes = len(np.unique(y))

        fold_metrics, X_tests, y_trues, y_preds, y_probas = [], [], [], [], []

        for train_idx, test_idx in tqdm(cv.split(X, y), total=n_splits, desc="Cross-validation"):
            X_test, y_test = X.iloc[test_idx], y[test_idx]
            y_pred, y_proba = self._fit_predict(X.iloc[train_idx], y[train_idx], X_test, n_classes, predict_proba)

            fold_metrics.append(self._compute_metrics(y_test, y_pred, y_proba))
            X_tests.append(X_test)
            y_trues.append(y_test)
            y_preds.append(y_pred)
            y_probas.append(y_proba)

        return fold_metrics, X_tests, y_trues, y_preds, y_probas


    @staticmethod
    def summarize_folds(fold_metrics: List[Dict[str, float]]) -> Dict[str, float]:
        """Mean of each metric over the folds, plus its sample standard deviation as `<metric>_std`."""
        folds = pd.DataFrame(fold_metrics)
        means, stds = folds.mean(), folds.std(ddof=1)

        summary = {}
        for metric in folds.columns:
            if not np.isnan(means[metric]):
                summary[metric] = round(float(means[metric]), 6)
                summary[f"{metric}_std"] = round(float(stds[metric]), 6)
        return summary


    def cross_validate(
        self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray], n_splits: int = 5, predict_proba: bool = True
    ):
        fold_metrics, X_tests, y_trues, y_preds, y_probas = self.measure_folds(X, y, n_splits, predict_proba)

        return (
            self.summarize_folds(fold_metrics),
            np.vstack(X_tests),
            np.concatenate(y_trues),
            np.concatenate(y_preds),
            np.vstack(y_probas)
        )
        
    
    def cross_val_predict_summary(
        self, X: Union[pd.DataFrame, np.ndarray], y: Union[pd.Series, np.ndarray], cv: int = 5
    ):
        X, y = self._validate_inputs(X, y)
        y_pred = cross_val_predict(self.model, X, y, cv=cv, method="predict")

        n_classes = len(np.unique(y))
        if hasattr(self.model, "predict_proba"):
            y_proba = cross_val_predict(self.model, X, y, cv=cv, method="predict_proba")
        else:
            y_proba = np.zeros((len(y), n_classes), dtype=float)

        metrics = self._compute_metrics(y, y_pred, y_proba)
        return pd.DataFrame([metrics]), X, y, y_pred, y_proba
    

    def cross_validate_with_mlflow(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        n_splits: int = 5,
        predict_proba: bool = True,
        mlflow=None,
        experiment_name: str = "default"
    ):
        """Cross-validates inside an MLflow run and logs the mean and standard deviation of the folds."""
        from mlflow.models.signature import infer_signature

        mlflow.set_experiment(experiment_name)
        estimator = self.model.steps[-1][1] if hasattr(self.model, "steps") else self.model
        model_name = type(estimator).__name__

        with mlflow.start_run(run_name=model_name):
            fold_metrics, X_tests, y_trues, y_preds, y_probas = self.measure_folds(X, y, n_splits, predict_proba)
            final_metrics = self.summarize_folds(fold_metrics)

            mlflow.log_metrics(final_metrics)

            X_example = X_tests[-1]
            signature = infer_signature(X_example, self.model.predict(X_example))
            
            mlflow.set_tag("estimator", model_name)
            
            mlflow.sklearn.log_model(
                sk_model=self.model,
                serialization_format="cloudpickle",
                artifact_path=model_name,
                signature=signature,
                input_example=X_example
            )


        return (
            final_metrics,
            np.vstack(X_tests),
            np.concatenate(y_trues),
            np.concatenate(y_preds),
            np.vstack(y_probas)
        )
