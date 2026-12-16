"""
Surrogate (proxy) fidelity analysis (Reviewer 2, comment 1: "actual advantage
of the surrogate-assisted approach").

For a set of candidate subsets the validation score of the LightGBM proxy is
compared with the validation score of the full stacking ensemble that the
proxy replaces during search:

* rank agreement : Spearman rho and Kendall tau (overall and per group)
* top-k overlap  : how many of the proxy's best subsets are also best for
                   the full model
* cost           : wall-clock seconds per evaluation and speed-up factor

Only training and validation data are used.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from .config import ObjectiveConfig
from .evaluation import fit_evaluate, subset_key
from .fitness import SubsetFitness
from .models import build_stacking
from .preprocess import PreparedData


def sample_subsets(feature_names: Sequence[str], n: int, kmin: int, kmax: int,
                   seed: int) -> List[List[str]]:
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        k = int(rng.integers(kmin, kmax + 1))
        idx = np.sort(rng.choice(len(feature_names), size=k, replace=False))
        feats = [feature_names[i] for i in idx]
        key = subset_key(feats)
        if key not in seen:
            seen.add(key)
            out.append(feats)
    return out


def run_fidelity(data: PreparedData, groups: dict, out_csv: Path,
                 objective: ObjectiveConfig = ObjectiveConfig(), seed: int = 42,
                 verbose: bool = True) -> pd.DataFrame:
    """groups: {"random": [subsets], "optimizer_solutions": [subsets], ...}"""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done = set(zip(df["group"], df["subset_key"])) if len(df) else set()
    fitness = SubsetFitness(data.X_train, data.y_train, data.X_val, data.y_val,
                            surrogate_seed=seed, objective=objective)
    todo = [(g, s) for g, subs in groups.items() for s in subs if (g, subset_key(s)) not in done]
    for i, (group, feats) in enumerate(todo, start=1):
        mask = data.features_to_mask(feats)
        t0 = time.perf_counter()
        fitness.cache.clear()
        comp = fitness.components(mask)
        proxy_s = time.perf_counter() - t0
        full = fit_evaluate(data, feats, build_stacking, seed, evaluate_test=False)
        row = {
            "group": group,
            "subset_key": subset_key(feats),
            "features": "|".join(f for f in data.feature_names if f in set(feats)),
            "n_features": len(feats),
            "proxy_fitness": comp["fitness"],
            "proxy_val_pr_auc": comp["pr_auc"],
            "proxy_seconds": proxy_s,
            "full_val_PR_AUC": full["val_PR_AUC"],
            "full_val_PR_AUC_trapz": full["val_PR_AUC_trapz"],
            "full_val_F1": full["val_F1"],
            "full_seconds": full["train_time_s"],
        }
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_csv(out_csv, index=False)
        if verbose and (i % 10 == 0 or i == len(todo)):
            print(f"  fidelity {i}/{len(todo)} done")
    return df


def fidelity_summary(df: pd.DataFrame, top_k: int = 10,
                     full_col: str = "full_val_PR_AUC_trapz") -> pd.DataFrame:
    """
    Rank agreement between the proxy score used during search and the full
    stacking score. By default both use the same PR-AUC definition as the
    search objective (trapezoidal); pass full_col="full_val_PR_AUC" for AP.
    """
    rows = []
    for name, part in [("all", df)] + list(df.groupby("group")):
        part = part.dropna(subset=["proxy_val_pr_auc", full_col])
        if len(part) < 3:
            continue
        rho = spearmanr(part["proxy_val_pr_auc"], part[full_col])
        tau = kendalltau(part["proxy_val_pr_auc"], part[full_col])
        k = min(top_k, len(part))
        top_proxy = set(part.nlargest(k, "proxy_val_pr_auc")["subset_key"])
        top_full = set(part.nlargest(k, full_col)["subset_key"])
        rows.append({
            "group": name,
            "n_subsets": len(part),
            "spearman_rho": float(rho.statistic),
            "spearman_p": float(rho.pvalue),
            "kendall_tau": float(tau.statistic),
            "kendall_p": float(tau.pvalue),
            "top_k": k,
            "top_k_overlap": len(top_proxy & top_full),
            "proxy_s_per_eval": float(part["proxy_seconds"].mean()),
            "full_s_per_eval": float(part["full_seconds"].mean()),
            "speedup": float(part["full_seconds"].mean() / part["proxy_seconds"].mean()),
            "proxy_pr_auc_range": float(part["proxy_val_pr_auc"].max() - part["proxy_val_pr_auc"].min()),
            "full_pr_auc_range": float(part[full_col].max() - part[full_col].min()),
        })
    return pd.DataFrame(rows)
