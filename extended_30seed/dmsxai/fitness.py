"""
Surrogate (proxy) fitness used by every optimizer -- manuscript Eq. 2:

    fitness = w_perf * PR-AUC_val + w_compact * (1 - k / D) + B_zone(k)

    PR-AUC_val : validation PR-AUC of a LightGBM proxy trained on the balanced
                 optimisation-training partition restricted to the subset
    B_zone(k)  : zone_bonus if min_features <= k <= max_features, else 0
    k < min_features -> fitness 0 (no model is trained)

The proxy is deterministic for a given subset, so results are cached per
search run. The cache is created fresh for every (optimizer, seed) run, so
search times remain comparable. Every call counts towards the budget,
including repeated (cached) and penalised candidates.
"""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
from lightgbm import LGBMClassifier

from .config import ObjectiveConfig
from .metrics import pr_auc


class SubsetFitness:
    def __init__(self, X_train, y_train, X_val, y_val, *, surrogate_seed: int,
                 objective: ObjectiveConfig = ObjectiveConfig(), n_jobs: int = -1):
        self.X_train = np.ascontiguousarray(X_train, dtype=np.float64)
        self.y_train = np.asarray(y_train)
        self.X_val = np.ascontiguousarray(X_val, dtype=np.float64)
        self.y_val = np.asarray(y_val)
        self.dim = self.X_train.shape[1]
        self.seed = surrogate_seed
        self.obj = objective
        self.n_jobs = n_jobs
        self.cache: Dict[bytes, Dict] = {}
        self.n_calls = 0
        self.n_trained = 0
        self.train_seconds = 0.0

    def _build(self):
        return LGBMClassifier(
            n_estimators=self.obj.surrogate_estimators,
            learning_rate=self.obj.surrogate_learning_rate,
            random_state=self.seed,
            n_jobs=self.n_jobs,
            verbose=-1,
        )

    def components(self, mask) -> Dict:
        mask = np.asarray(mask, dtype=bool)
        key = np.packbits(mask).tobytes()
        if key in self.cache:
            return self.cache[key]
        k = int(mask.sum())
        if k < self.obj.min_features:
            res = {"fitness": 0.0, "pr_auc": float("nan"), "n_features": k}
        else:
            idx = np.flatnonzero(mask)
            t0 = time.perf_counter()
            model = self._build()
            model.fit(self.X_train[:, idx], self.y_train)
            prob = model.predict_proba(self.X_val[:, idx])[:, 1]
            self.train_seconds += time.perf_counter() - t0
            self.n_trained += 1
            score = pr_auc(self.y_val, prob, self.obj.pr_metric)
            bonus = self.obj.zone_bonus if self.obj.min_features <= k <= self.obj.max_features else 0.0
            fit = self.obj.w_perf * score + self.obj.w_compact * (1.0 - k / self.dim) + bonus
            res = {"fitness": float(fit), "pr_auc": float(score), "n_features": k}
        self.cache[key] = res
        return res

    def __call__(self, mask) -> float:
        self.n_calls += 1
        return self.components(mask)["fitness"]
