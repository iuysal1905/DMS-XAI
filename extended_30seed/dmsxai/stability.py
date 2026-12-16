"""
Feature-selection stability across independent optimizer runs.

nogueira_stability : estimator of Nogueira, Sechidis & Brown (2018),
                     "On the Stability of Feature Selection Algorithms",
                     JMLR 18(174):1-54. Valid for subsets of varying size;
                     1 = identical subsets, ~0 = random selection.
                     Asymptotic variance and confidence interval follow the
                     authors' reference implementation.
pairwise_jaccard   : mean pairwise Jaccard index (for comparison with the
                     earlier analysis).
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm


def nogueira_stability(Z, alpha: float = 0.05) -> Dict[str, float]:
    Z = np.asarray(Z, dtype=float)
    M, d = Z.shape
    if M < 2:
        return {"stability": float("nan"), "variance": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan")}
    p = Z.mean(axis=0)
    k = Z.sum(axis=1)
    kbar = k.mean()
    denom = (kbar / d) * (1 - kbar / d)
    if denom == 0:
        return {"stability": 1.0, "variance": 0.0, "ci_low": 1.0, "ci_high": 1.0}
    stab = 1 - (M / (M - 1)) * np.mean(p * (1 - p)) / denom
    phi = np.empty(M)
    for i in range(M):
        phi[i] = (1 / denom) * (
            np.mean(Z[i] * p) - (k[i] * kbar) / d ** 2
            + (stab / 2) * ((2 * k[i] * kbar) / d ** 2 - k[i] / d - kbar / d + 1)
        )
    var = 4 / M ** 2 * np.sum((phi - phi.mean()) ** 2)
    z = norm.ppf(1 - alpha / 2)
    half = z * np.sqrt(var)
    return {"stability": float(stab), "variance": float(var),
            "ci_low": float(stab - half), "ci_high": float(stab + half)}


def pairwise_jaccard(subsets: Sequence[set]) -> np.ndarray:
    vals = [len(a & b) / len(a | b) for a, b in combinations(subsets, 2) if (a | b)]
    return np.asarray(vals, dtype=float)


def selection_frequency(masks: np.ndarray, feature_names: Sequence[str],
                        run_scores: np.ndarray | None = None) -> pd.DataFrame:
    masks = np.asarray(masks, dtype=bool)
    out = pd.DataFrame({
        "Feature": list(feature_names),
        "Count": masks.sum(axis=0),
        "Frequency": masks.mean(axis=0),
    })
    if run_scores is not None:
        scores = np.asarray(run_scores, dtype=float)
        out["Mean_fitness_when_selected"] = [
            float(scores[masks[:, j]].mean()) if masks[:, j].any() else float("nan")
            for j in range(masks.shape[1])
        ]
    out["Feature_order"] = np.arange(len(feature_names))
    sort_cols = ["Frequency"] + (["Mean_fitness_when_selected"] if run_scores is not None else [])
    out = out.sort_values(sort_cols + ["Feature_order"],
                          ascending=[False] * len(sort_cols) + [True]).reset_index(drop=True)
    return out.drop(columns="Feature_order")


def stability_summary(masks: np.ndarray) -> Dict[str, float]:
    masks = np.asarray(masks, dtype=bool)
    subsets = [frozenset(np.flatnonzero(m)) for m in masks]
    jac = pairwise_jaccard([set(s) for s in subsets])
    nog = nogueira_stability(masks)
    sizes = masks.sum(axis=1)
    return {
        "runs": len(masks),
        "nogueira": nog["stability"],
        "nogueira_ci_low": nog["ci_low"],
        "nogueira_ci_high": nog["ci_high"],
        "jaccard_mean": float(jac.mean()) if len(jac) else float("nan"),
        "jaccard_sd": float(jac.std(ddof=1)) if len(jac) > 1 else float("nan"),
        "unique_subsets": len(set(subsets)),
        "size_mean": float(sizes.mean()),
        "size_sd": float(sizes.std(ddof=1)) if len(sizes) > 1 else 0.0,
        "size_min": int(sizes.min()),
        "size_max": int(sizes.max()),
    }
