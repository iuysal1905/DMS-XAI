"""
Multi-seed, multi-optimizer search experiment (Reviewer 2, comment 1).

Each (optimizer, seed) pair is an independent run with a fresh proxy cache.
Runs are appended to a CSV as soon as they finish, so the experiment can be
interrupted and resumed. Runs may be executed in parallel processes; set
`lgbm_threads` so that workers x threads <= physical cores.

Note on threads: LightGBM results can differ in the last floating-point digits
with a different number of threads. Use the same `lgbm_threads` for the whole
experiment (it is recorded in the CSV).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import ObjectiveConfig, SearchConfig
from .fitness import SubsetFitness
from .optimizers import run_optimizer
from .preprocess import PreparedData


def _one_run(X_train, y_train, X_val, y_val, feature_names, dataset, optimizer, seed,
             search_cfg: SearchConfig, objective: ObjectiveConfig, lgbm_threads: int) -> dict:
    fitness = SubsetFitness(X_train, y_train, X_val, y_val, surrogate_seed=seed,
                            objective=objective, n_jobs=lgbm_threads)
    res = run_optimizer(optimizer, fitness, len(feature_names), seed, search_cfg)
    comp = fitness.components(res.best_mask)
    feats = [f for f, m in zip(feature_names, res.best_mask) if m]
    return {
        "dataset": dataset,
        "optimizer": optimizer,
        "seed": seed,
        "fitness": res.best_fitness,
        "val_pr_auc_proxy": comp["pr_auc"],
        "n_features": int(res.best_mask.sum()),
        "features": "|".join(feats),
        "mask": "".join("1" if m else "0" for m in res.best_mask),
        "search_time_s": res.elapsed_s,
        "proxy_train_time_s": fitness.train_seconds,
        "n_calls": res.n_calls,
        "n_unique_trained": res.n_trained,
        "history": json.dumps([round(h, 10) for h in res.history]),
        "size_history": json.dumps(res.size_history),
        "lgbm_threads": lgbm_threads,
        "n_particles": search_cfg.n_particles,
        "max_iter": search_cfg.max_iter,
    }


def search_csv_path(results: Path, dataset: str) -> Path:
    return Path(results) / "search" / f"{dataset}_search_runs.csv"


def load_search_runs(results: Path, dataset: str) -> pd.DataFrame:
    path = search_csv_path(results, dataset)
    if not path.exists():
        return pd.DataFrame()
    # keep leading zeros of the bit-string masks
    return pd.read_csv(path, dtype={"mask": str})


def run_search_experiment(data: PreparedData, optimizers: Sequence[str], seeds: Sequence[int],
                          results: Path, search_cfg: SearchConfig = SearchConfig(),
                          objective: ObjectiveConfig = ObjectiveConfig(),
                          n_workers: int = 1, lgbm_threads: int = -1,
                          verbose: bool = True) -> pd.DataFrame:
    path = search_csv_path(results, data.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = load_search_runs(results, data.name)
    done_pairs = set(zip(done["optimizer"], done["seed"])) if len(done) else set()
    # Interleave optimizers per seed so partial results stay balanced.
    tasks = [(o, s) for s in seeds for o in optimizers if (o, s) not in done_pairs]
    total = len(optimizers) * len(seeds)
    if verbose:
        print(f"[{data.name}] {total - len(tasks)}/{total} runs already done, {len(tasks)} to go "
              f"(workers={n_workers}, lgbm_threads={lgbm_threads}).")
    if not tasks:
        return load_search_runs(results, data.name)

    args = (data.X_train, data.y_train, data.X_val, data.y_val, list(data.feature_names), data.name)
    t_start = time.perf_counter()

    def _record(row, k):
        header = not path.exists()
        pd.DataFrame([row]).to_csv(path, mode="a", header=header, index=False)
        if verbose:
            elapsed = time.perf_counter() - t_start
            eta = elapsed / k * (len(tasks) - k)
            print(f"  [{k:>3}/{len(tasks)}] {row['optimizer']:<12} seed={row['seed']:<4} "
                  f"fitness={row['fitness']:.6f} k={row['n_features']:<2} "
                  f"t={row['search_time_s']:.0f}s | elapsed {elapsed/60:.1f} min, ETA {eta/60:.1f} min")

    if n_workers == 1:
        for k, (opt, seed) in enumerate(tasks, start=1):
            _record(_one_run(*args, opt, seed, search_cfg, objective, lgbm_threads), k)
    else:
        try:
            gen = Parallel(n_jobs=n_workers, return_as="generator_unordered")(
                delayed(_one_run)(*args, opt, seed, search_cfg, objective, lgbm_threads)
                for opt, seed in tasks)
        except (TypeError, ValueError):  # older joblib
            gen = Parallel(n_jobs=n_workers, return_as="generator")(
                delayed(_one_run)(*args, opt, seed, search_cfg, objective, lgbm_threads)
                for opt, seed in tasks)
        for k, row in enumerate(gen, start=1):
            _record(row, k)
    return load_search_runs(results, data.name)


def runs_to_masks(df: pd.DataFrame) -> np.ndarray:
    return np.array([[c == "1" for c in m] for m in df["mask"].astype(str)], dtype=bool)


def histories(df: pd.DataFrame, column: str = "history") -> np.ndarray:
    return np.array([json.loads(h) for h in df[column]], dtype=float)
