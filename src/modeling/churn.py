"""Data preparation and tuned models shared by `main.ipynb` and `scripts/evaluate.py`.

Every encoder and scaler lives inside the pipeline, so calling `fit` on the training rows
(or on the training part of a fold) never looks at the rows used to measure the model.
"""
from typing import Any, Dict

import catboost as cb
import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    StandardScaler,
)

SEED = 42
TARGET = "Exited"

POLYNOMIAL = ["Age", "Balance"]
STANDARD = ["CreditScore", "Balance", "EstimatedSalary", "Point Earned"]
ONE_HOT = ["Gender", "NumOfProducts", "HasCrCard", "IsActiveMember", "Satisfaction Score", "Geography"]

# Raw columns the models read. `Complain` stays out: it repeats the target almost row by row.
RAW_COLUMNS = [
    "Age", "Balance", "CreditScore", "EstimatedSalary", "Point Earned", "Card Type",
    "Gender", "NumOfProducts", "HasCrCard", "IsActiveMember", "Satisfaction Score", "Geography",
]

# Columns after the preparation, in the order the models receive them.
FEATURE_NAMES = [
    "Age_poly", "Balance_poly", "Age^2_poly", "Age Balance_poly", "Balance^2_poly",
    "CreditScore_StandardScaler", "Balance_StandardScaler", "EstimatedSalary_StandardScaler",
    "Point Earned_StandardScaler", "Card_Type_OrdinalEncoder", "BalanceCategory_Encoded",
    "AgeGroup_Encoded", "Gender_Male", "NumOfProducts_2", "NumOfProducts_3", "NumOfProducts_4",
    "HasCrCard_1", "IsActiveMember_1", "Satisfaction Score_2", "Satisfaction Score_3",
    "Satisfaction Score_4", "Satisfaction Score_5", "Geography_Germany", "Geography_Spain",
]

# Found by an earlier Optuna search that cross-validated on all 10,000 rows (cells 63 to 65 of
# the notebook, commented out).
V2_PARAMS: Dict[str, Dict[str, Any]] = {
    "XGBoost_V2": {
        "learning_rate": 0.021301971828157053,
        "n_estimators": 924,
        "max_depth": 5,
        "max_delta_step": 1,
        "min_child_weight": 4,
        "subsample": 0.6328346688179569,
        "colsample_bytree": 0.6424445067545931,
        "gamma": 3.0573523847244175,
        "reg_lambda": 0.002300484578591232,
        "alpha": 0.0051958527400167796,
        "random_state": 42,
        "verbosity": 0,
        "eval_metric": "logloss",
        "objective": "binary:logistic",
    },
    "LightGBM_V2": {
        "learning_rate": 0.009750174656605408,
        "n_estimators": 3363,
        "num_leaves": 36,
        "max_depth": 12,
        "min_data_in_leaf": 20,
        "subsample": 0.8777970436788974,
        "colsample_bytree": 0.9019184588345118,
        "reg_alpha": 0.0021274708551876553,
        "reg_lambda": 0.025819955908171165,
        "max_bin": 418,
        "class_weight": "balanced",
        "min_split_gain": 0.2906013999631909,
        "verbose": -1,
    },
    "CatBoost_V2": {
        "iterations": 673,
        "learning_rate": 0.008469286522754837,
        "depth": 7,
        "subsample": 0.9832054483697729,
        "colsample_bylevel": 0.8561192517887399,
        "min_data_in_leaf": 76,
        "l2_leaf_reg": 0.6769650538963496,
        "grow_policy": "Lossguide",
        "border_count": 235,
        "od_type": "Iter",
        "bootstrap_type": "Bernoulli",
        "verbose": 0,
    },
}


def age_group(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.apply(
        pd.cut,
        bins=[0, 25, 35, 45, 55, 65, 100],
        labels=["0-24", "25-34", "35-44", "45-54", "55-64", "65+"],
    )


def balance_category(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.apply(
        pd.cut,
        bins=[-float("inf"), 0, 10000, 20000, float("inf")],
        labels=["Negative", "Low", "Medium", "High"],
    )


def build_preprocessor() -> ColumnTransformer:
    """Same columns, in the same order, as cells 27 to 57 of the notebook."""
    return ColumnTransformer([
        ("polynomial", Pipeline([
            ("expand", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
        ]), POLYNOMIAL),
        ("standard", StandardScaler(), STANDARD),
        ("card_type", OrdinalEncoder(categories=[["DIAMOND", "PLATINUM", "GOLD", "SILVER"]]), ["Card Type"]),
        ("balance_category", Pipeline([
            ("bin", FunctionTransformer(balance_category)),
            ("encode", OrdinalEncoder(categories=[["High", "Medium", "Low", "Negative"]])),
        ]), ["Balance"]),
        ("age_group", Pipeline([
            ("bin", FunctionTransformer(age_group)),
            ("encode", OrdinalEncoder(categories=[["65+", "55-64", "45-54", "35-44", "25-34", "0-24"]])),
        ]), ["Age"]),
        ("one_hot", OneHotEncoder(drop="first", sparse_output=False), ONE_HOT),
    ])


def with_preprocessing(classifier: Any) -> Pipeline:
    return Pipeline([("features", build_preprocessor()), ("model", classifier)])


def build_v2_models(threads: int = 4) -> Dict[str, Pipeline]:
    return {
        "XGBoost_V2": with_preprocessing(xgb.XGBClassifier(**V2_PARAMS["XGBoost_V2"], n_jobs=threads)),
        "LightGBM_V2": with_preprocessing(lgb.LGBMClassifier(**V2_PARAMS["LightGBM_V2"], n_jobs=threads)),
        "CatBoost_V2": with_preprocessing(cb.CatBoostClassifier(
            **V2_PARAMS["CatBoost_V2"], thread_count=threads, allow_writing_files=False)),
    }
