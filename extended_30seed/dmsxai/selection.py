"""
Subset definitions used in the controlled comparison.

final_subset_from_runs : pre-specified, validation-only rule that turns the
                         30 QBPSO runs into ONE deployable subset (no test
                         data involved). Default rule = "consensus".
mi_top_k               : mutual-information filter (manuscript baseline),
                         fitted on the balanced optimisation-training data.
lgbm_importance_top_k  : embedded baseline (LightGBM gain importance).
random_subsets         : k features drawn uniformly at random.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_selection import mutual_info_classif

from .preprocess import PreparedData
from .search import runs_to_masks
from .stability import selection_frequency


def final_subset_from_runs(runs: pd.DataFrame, feature_names: Sequence[str],
                           rule: str = "consensus") -> Dict:
    """
    runs: rows of ONE optimizer (QBPSO) with columns mask, fitness, n_features.
    Uses validation-derived quantities only.
    """
    masks = runs_to_masks(runs)
    fitness = runs["fitness"].to_numpy(dtype=float)
    sizes = masks.sum(axis=1)
    freq = selection_frequency(masks, feature_names, fitness)
    subsets = ["|".join(f for f, m in zip(feature_names, row) if m) for row in masks]
    counts = Counter(subsets)

    if rule == "consensus":
        size_counts = Counter(sizes.tolist())
        top = max(size_counts.values())
        k = min(s for s, c in size_counts.items() if c == top)
        chosen = set(freq["Feature"].head(k))
        features = [f for f in feature_names if f in chosen]
        detail = f"top-{k} features by selection frequency (k = modal subset size)"
    elif rule == "modal":
        top = max(counts.values())
        candidates = [s for s, c in counts.items() if c == top]
        best = max(candidates, key=lambda s: fitness[[i for i, x in enumerate(subsets) if x == s]].mean())
        features = best.split("|")
        detail = f"most frequent exact subset ({top}/{len(subsets)} runs)"
    elif rule == "best":
        i = int(np.argmax(fitness))
        features = subsets[i].split("|")
        detail = f"subset of the run with the highest validation fitness (seed {runs.iloc[i]['seed']})"
    else:
        raise ValueError(rule)

    key = "|".join(features)
    return {
        "rule": rule,
        "detail": detail,
        "features": features,
        "n_features": len(features),
        "returned_by_runs": int(counts.get(key, 0)),
        "frequency_table": freq,
    }


def mi_top_k(data: PreparedData, k: int, seed: int = 42) -> List[str]:
    discrete = np.array([f in data.categorical for f in data.feature_names])
    scores = mutual_info_classif(data.X_train, data.y_train, discrete_features=discrete,
                                 n_neighbors=3, random_state=seed)
    ranking = pd.Series(scores, index=data.feature_names).sort_values(ascending=False, kind="stable")
    chosen = set(ranking.index[:k])
    return [f for f in data.feature_names if f in chosen]


def mi_ranking(data: PreparedData, seed: int = 42) -> pd.DataFrame:
    discrete = np.array([f in data.categorical for f in data.feature_names])
    scores = mutual_info_classif(data.X_train, data.y_train, discrete_features=discrete,
                                 n_neighbors=3, random_state=seed)
    return (pd.DataFrame({"Feature": data.feature_names, "MI": scores})
            .sort_values("MI", ascending=False, kind="stable").reset_index(drop=True))


def lgbm_importance_top_k(data: PreparedData, k: int, seed: int = 42) -> List[str]:
    model = LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=seed,
                           importance_type="gain", verbose=-1)
    model.fit(data.frame("train"), data.y_train)
    ranking = pd.Series(model.feature_importances_, index=data.feature_names) \
        .sort_values(ascending=False, kind="stable")
    chosen = set(ranking.index[:k])
    return [f for f in data.feature_names if f in chosen]


def random_subsets(feature_names: Sequence[str], k: int, seeds: Sequence[int]) -> List[List[str]]:
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        idx = np.sort(rng.choice(len(feature_names), size=k, replace=False))
        out.append([feature_names[i] for i in idx])
    return out
