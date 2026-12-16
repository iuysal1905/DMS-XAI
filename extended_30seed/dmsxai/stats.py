"""
Paired statistical comparison of optimizers over common seeds.

Friedman test across all optimizers (blocks = seeds), average ranks, and
two-sided Wilcoxon signed-rank tests of the reference optimizer (QBPSO)
against every other optimizer with Holm correction. Effect size is the
matched-pairs rank-biserial correlation (positive = reference better).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i]))
        adj[i] = running
    return adj


def rank_biserial(diff) -> float:
    d = np.asarray(diff, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = rankdata(np.abs(d))
    w_pos, w_neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def compare_to_reference(df: pd.DataFrame, value: str, reference: str = "QBPSO",
                         group: str = "optimizer", block: str = "seed",
                         higher_is_better: bool = True) -> Tuple[Dict, pd.DataFrame]:
    pivot = df.pivot_table(index=block, columns=group, values=value, aggfunc="first").dropna()
    groups = list(pivot.columns)
    sign = 1.0 if higher_is_better else -1.0

    if len(groups) >= 3 and len(pivot) >= 2:
        fr = friedmanchisquare(*[pivot[g].values for g in groups])
        friedman = {"statistic": float(fr.statistic), "p": float(fr.pvalue)}
    else:
        friedman = {"statistic": float("nan"), "p": float("nan")}
    ranks = pivot.mul(sign).rank(axis=1, ascending=False, method="average").mean()

    rows, raw_p = [], []
    for g in groups:
        if g == reference:
            continue
        diff = sign * (pivot[reference].values - pivot[g].values)
        if np.allclose(diff, 0):
            stat, p = float("nan"), 1.0
        else:
            res = wilcoxon(pivot[reference].values, pivot[g].values,
                           alternative="two-sided", zero_method="wilcox")
            stat, p = float(res.statistic), float(res.pvalue)
        raw_p.append(p)
        rows.append({
            "comparison": f"{reference} vs {g}",
            "other": g,
            "wins": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
            "losses": int((diff < 0).sum()),
            "median_diff": float(np.median(sign * diff)),
            "wilcoxon_stat": stat,
            "p": p,
            "rank_biserial": rank_biserial(diff),
        })
    pairwise = pd.DataFrame(rows)
    if len(pairwise):
        pairwise["p_holm"] = holm(pairwise["p"].values)
    summary = {
        "n_blocks": int(len(pivot)),
        "friedman_stat": friedman["statistic"],
        "friedman_p": friedman["p"],
        "mean_ranks": ranks.sort_values().to_dict(),
    }
    return summary, pairwise


def mean_sd(series: pd.Series, digits: int = 4) -> str:
    s = pd.Series(series).dropna()
    if len(s) == 0:
        return "–"
    if len(s) == 1:
        return f"{s.iloc[0]:.{digits}f}"
    return f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}"
