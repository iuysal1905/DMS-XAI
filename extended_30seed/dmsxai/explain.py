"""
TreeSHAP explanation of the frozen final subset (manuscript Section 3.5).

A separate XGBoost explanatory model (same hyper-parameters as the XGBoost
base learner) is trained on the balanced optimisation-training data restricted
to the frozen subset. SHAP values are computed for a fixed random sample of
5,000 external-test instances (seed 42); test labels are not used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .models import build_xai_xgb
from .plotting import save, style
from .preprocess import PreparedData


def shap_analysis(data: PreparedData, features: Sequence[str], out_dir: Path, name: str,
                  sample_size: int = 5000, seed: int = 42):
    import shap

    feats = [f for f in data.feature_names if f in set(features)]
    Xtr = data.frame("train", feats)
    Xte = data.frame("test", feats)
    model = build_xai_xgb(seed)
    model.fit(Xtr, data.y_train)

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(Xte), size=min(sample_size, len(Xte)), replace=False))
    sample = Xte.iloc[idx].reset_index(drop=True)
    explainer = shap.TreeExplainer(model)
    sv = explainer(sample)

    importance = (pd.DataFrame({"Feature": feats, "Mean_abs_SHAP": np.abs(sv.values).mean(axis=0)})
                  .sort_values("Mean_abs_SHAP", ascending=False).reset_index(drop=True))
    importance.insert(0, "Rank", np.arange(1, len(importance) + 1))

    style()
    plt.figure(figsize=(6.0, 0.45 * len(feats) + 1.6))
    shap.plots.beeswarm(sv, max_display=len(feats), show=False)
    plt.xlabel("SHAP value (impact on model output)")
    plt.tight_layout()
    save(plt.gcf(), out_dir, name)
    return importance, sv
