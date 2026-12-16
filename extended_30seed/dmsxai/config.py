"""
Central configuration for the DMS-XAI revision experiments.

Every constant that defines the method reported in the manuscript lives here,
so that the notebooks, the command-line runner and the tests all use the same
values. Values marked (manuscript) reproduce the configuration of the
submitted revision; values marked (revision) are new for the second round.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import List, Tuple

# ----------------------------------------------------------------------------
# Paths (always relative to the project root, independent of the notebook cwd)
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"


def results_dir(smoke: bool = False) -> Path:
    """Results go to results/ (full runs) or results_smoke/ (smoke tests)."""
    path = PROJECT_ROOT / ("results_smoke" if smoke else "results")
    path.mkdir(parents=True, exist_ok=True)
    return path


# ----------------------------------------------------------------------------
# Data partition (manuscript) -- fixed for every experiment
# ----------------------------------------------------------------------------
DATA_SEED = 42            # split, SMOTENC, MI ranking, SHAP sample
VALIDATION_SIZE = 0.20    # stratified 80/20 split of the development data
SMOTENC_K_NEIGHBORS = 5

DATASETS = ("nsl_kdd", "unsw_nb15")
DATASET_LABELS = {"nsl_kdd": "NSL-KDD", "unsw_nb15": "UNSW-NB15"}

# ----------------------------------------------------------------------------
# Feature-selection objective (manuscript, Eq. 2)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ObjectiveConfig:
    w_perf: float = 0.92
    w_compact: float = 0.06
    zone_bonus: float = 0.015
    min_features: int = 6          # subsets with fewer features receive fitness 0
    max_features: int = 10         # upper end of the target zone (bonus only)
    surrogate_estimators: int = 80
    surrogate_learning_rate: float = 0.05
    # "trapezoid" = auc(recall, precision), exactly as in the submitted code.
    # "ap" = average precision. Kept at "trapezoid" so that the search is the
    # one described in the manuscript; all *reported* PR-AUC values use AP.
    pr_metric: str = "trapezoid"


# ----------------------------------------------------------------------------
# Search budget (manuscript) and optimizer comparison (revision)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class SearchConfig:
    n_particles: int = 25          # population size for every optimizer
    max_iter: int = 40             # iterations / generations
    # -> every optimizer receives exactly n_particles * max_iter = 1000
    #    objective calls (repeated candidates included)
    qbpso_alpha_start: float = 1.0
    qbpso_alpha_end: float = 0.5
    # Binary PSO (Kennedy & Eberhart, 1997)
    bpso_w_start: float = 0.9
    bpso_w_end: float = 0.4
    bpso_c1: float = 2.0
    bpso_c2: float = 2.0
    bpso_vmax: float = 6.0
    # Genetic algorithm
    ga_crossover_rate: float = 0.9
    ga_tournament_k: int = 3
    ga_elite: int = 2
    ga_mutation_rate: float | None = None   # None -> 1 / n_features
    # Differential evolution (DE/rand/1/bin)
    de_f: float = 0.5
    de_cr: float = 0.9

    @property
    def budget(self) -> int:
        return self.n_particles * self.max_iter


OPTIMIZERS: Tuple[str, ...] = (
    "QBPSO", "BPSO", "GA", "GWO", "WOA", "DE", "RandomSearch",
)
REFERENCE_OPTIMIZER = "QBPSO"

# 30 independent optimizer seeds; 42 is the seed of the submitted run.
SEARCH_SEEDS: List[int] = [42 + 10 * i for i in range(30)]

# ----------------------------------------------------------------------------
# Downstream evaluation (manuscript)
# ----------------------------------------------------------------------------
MODEL_SEED = 42                       # stacking seed for subset comparisons
STABILITY_MODEL_SEEDS = [7, 17, 29, 42, 53, 67, 79, 97, 113, 131]
RANDOM_SUBSET_SEEDS: List[int] = [42 + 10 * i for i in range(30)]

# Final-subset rule, fixed BEFORE any test-set evaluation (revision).
#   "consensus": top-k features by selection frequency over the 30 QBPSO
#                runs, k = modal subset size (ties -> smaller k).
#   "modal":     the most frequently returned exact subset.
#   "best":      subset of the run with the highest validation fitness.
FINAL_SUBSET_RULE = "consensus"

# ----------------------------------------------------------------------------
# Surrogate fidelity (revision)
# ----------------------------------------------------------------------------
FIDELITY_N_RANDOM = 100
FIDELITY_SEED = 2024

# ----------------------------------------------------------------------------
# SHAP (manuscript)
# ----------------------------------------------------------------------------
SHAP_SAMPLE_SIZE = 5000

# ----------------------------------------------------------------------------
# Smoke-test overrides
# ----------------------------------------------------------------------------
SMOKE_SEARCH = SearchConfig(n_particles=6, max_iter=3)
SMOKE_SEEDS = [42, 52]


def run_settings(smoke: bool = False) -> dict:
    """Experiment sizes used by the notebooks (full run vs smoke test)."""
    if smoke:
        return {
            "search": SMOKE_SEARCH,
            "seeds": SMOKE_SEEDS,
            "random_subset_seeds": RANDOM_SUBSET_SEEDS[:3],
            "stability_seeds": STABILITY_MODEL_SEEDS[:2],
            "fidelity_n_random": 6,
            "fidelity_max_optimizer_subsets": 4,
            "shap_sample": 500,
            "include_svm": False,
            "profile_n_single": 100,
        }
    return {
        "search": SearchConfig(),
        "seeds": SEARCH_SEEDS,
        "random_subset_seeds": RANDOM_SUBSET_SEEDS,
        "stability_seeds": STABILITY_MODEL_SEEDS,
        "fidelity_n_random": FIDELITY_N_RANDOM,
        "fidelity_max_optimizer_subsets": 60,
        "shap_sample": SHAP_SAMPLE_SIZE,
        "include_svm": True,
        "profile_n_single": 2000,
    }


def describe() -> dict:
    """Plain-dict snapshot of the configuration (saved with results)."""
    return {
        "data_seed": DATA_SEED,
        "validation_size": VALIDATION_SIZE,
        "objective": asdict(ObjectiveConfig()),
        "search": asdict(SearchConfig()),
        "optimizers": list(OPTIMIZERS),
        "search_seeds": SEARCH_SEEDS,
        "model_seed": MODEL_SEED,
        "stability_model_seeds": STABILITY_MODEL_SEEDS,
        "random_subset_seeds": RANDOM_SUBSET_SEEDS,
        "final_subset_rule": FINAL_SUBSET_RULE,
        "fidelity_n_random": FIDELITY_N_RANDOM,
        "shap_sample_size": SHAP_SAMPLE_SIZE,
    }
