"""
Downstream evaluation of a frozen feature subset.

Protocol (unchanged from the manuscript): fit on the balanced
optimisation-training partition, choose the F1-maximising threshold on the
validation partition, apply that frozen threshold once to the external test.
Validation and test metrics are returned with explicit prefixes
(val_*, test_*) so the two can never be confused in a table.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

from .metrics import binary_metrics, select_threshold_f1
from .models import build_stacking
from .preprocess import PreparedData


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def subset_key(features: Iterable[str]) -> str:
    return "|".join(sorted(features))


def fit_evaluate(data: PreparedData, features: Sequence[str] | None,
                 model_factory: Callable = build_stacking, seed: int = 42,
                 evaluate_test: bool = True, return_model: bool = False) -> Dict:
    feats = list(data.feature_names) if features is None else \
        [f for f in data.feature_names if f in set(features)]
    Xtr = data.frame("train", feats)
    Xva = data.frame("val", feats)

    model = model_factory(seed)
    t0 = time.perf_counter()
    model.fit(Xtr, data.y_train)
    train_s = time.perf_counter() - t0

    val_scores = _scores(model, Xva)
    thr, _ = select_threshold_f1(data.y_val, val_scores)
    out = {
        "features": "|".join(feats),
        "subset_key": subset_key(feats),
        "n_features": len(feats),
        "reduction_pct": 100.0 * (1 - len(feats) / data.n_features),
        "model_seed": seed,
        "train_time_s": train_s,
    }
    out.update({f"val_{k}": v for k, v in binary_metrics(data.y_val, val_scores, thr).items()})

    if evaluate_test:
        Xte = data.frame("test", feats)
        t1 = time.perf_counter()
        test_scores = _scores(model, Xte)
        inf_s = time.perf_counter() - t1
        out["test_inference_s"] = inf_s
        out["test_us_per_sample"] = 1e6 * inf_s / len(Xte)
        out.update({f"test_{k}": v for k, v in binary_metrics(data.y_test, test_scores, thr).items()})
    if return_model:
        out["_model"] = model
    return out


class SubsetEvaluationStore:
    """
    Resumable CSV store of downstream evaluations keyed by
    (subset, model name, model seed). The same subset returned by several
    optimizer runs is evaluated once.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.df = pd.read_csv(self.path) if self.path.exists() else pd.DataFrame()

    def _has(self, key, model_name, seed) -> bool:
        if self.df.empty:
            return False
        m = (self.df["subset_key"] == key) & (self.df["model"] == model_name) & (self.df["model_seed"] == seed)
        return bool(m.any())

    def get(self, features, model_name="stacking", seed=42) -> Dict | None:
        key = subset_key(features)
        if not self._has(key, model_name, seed):
            return None
        m = (self.df["subset_key"] == key) & (self.df["model"] == model_name) & (self.df["model_seed"] == seed)
        return self.df[m].iloc[0].to_dict()

    def evaluate(self, data: PreparedData, features, model_name: str = "stacking",
                 model_factory: Callable = build_stacking, seed: int = 42) -> Dict:
        cached = self.get(features, model_name, seed)
        if cached is not None:
            return cached
        row = fit_evaluate(data, features, model_factory, seed)
        row["model"] = model_name
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.df.to_csv(self.path, index=False)
        return row
