"""
Model factories.

build_stacking      : the final DMS-XAI classifier (manuscript Section 3.4),
                      identical to the submitted code.
build_lgbm_single   : a single LightGBM on the same subset, used as a lighter
                      deployment variant in the runtime / edge comparison.
build_xai_xgb       : separate XGBoost explanatory model for TreeSHAP
                      (manuscript Section 3.5).
baseline_classifiers: full-feature baselines (manuscript Table 3), rebuilt
                      under the leakage-safe protocol.
"""

from __future__ import annotations

from typing import Dict

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def _xgb(seed: int, n_jobs: int = -1) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, objective="binary:logistic", eval_metric="logloss",
        random_state=seed, n_jobs=n_jobs,
    )


def _cat(seed: int, n_jobs: int = -1) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=200, depth=6, learning_rate=0.05, loss_function="Logloss",
        random_seed=seed, verbose=False, thread_count=n_jobs, allow_writing_files=False,
    )


def _lgbm(seed: int, n_jobs: int = -1) -> LGBMClassifier:
    return LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=seed,
                          n_jobs=n_jobs, verbose=-1)


def build_stacking(seed: int = 42, n_jobs: int = -1) -> StackingClassifier:
    return StackingClassifier(
        estimators=[("xgb", _xgb(seed, n_jobs)), ("cat", _cat(seed, n_jobs)),
                    ("lgbm", _lgbm(seed, n_jobs))],
        final_estimator=LogisticRegression(max_iter=2000, random_state=seed),
        stack_method="predict_proba",
        cv=5,
        n_jobs=n_jobs,
        passthrough=False,
    )


def build_lgbm_single(seed: int = 42, n_jobs: int = -1) -> LGBMClassifier:
    return _lgbm(seed, n_jobs)


def build_xai_xgb(seed: int = 42, n_jobs: int = -1) -> XGBClassifier:
    return _xgb(seed, n_jobs)


def baseline_classifiers(seed: int = 42, include_svm: bool = True) -> Dict[str, object]:
    """Full-feature baselines. Linear / kernel models get train-fitted scaling."""
    models = {
        "LightGBM": _lgbm(seed),
        "XGBoost": _xgb(seed),
        "CatBoost": _cat(seed),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
    }
    if include_svm:
        # decision_function scores are used directly (no Platt scaling)
        models["SVM-RBF"] = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=seed))
    return models


MODEL_FACTORIES = {
    "stacking": build_stacking,
    "lgbm_single": build_lgbm_single,
}
