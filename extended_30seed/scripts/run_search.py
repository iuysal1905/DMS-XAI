"""
Command-line runner for the long multi-seed search (same code as notebook 02).

Recommended for UNSW-NB15, which takes many hours: run it in a terminal so
that closing the browser does not interrupt it. Runs are resumable.

Examples
--------
python scripts/run_search.py --dataset nsl_kdd --workers 4 --threads 4
python scripts/run_search.py --dataset unsw_nb15 --workers 4 --threads 4
python scripts/run_search.py --dataset nsl_kdd --smoke
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmsxai import config  # noqa: E402
from dmsxai.preprocess import prepare_dataset  # noqa: E402
from dmsxai.search import run_search_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=config.DATASETS)
    ap.add_argument("--workers", type=int, default=1, help="parallel runs (processes)")
    ap.add_argument("--threads", type=int, default=-1, help="LightGBM threads per run")
    ap.add_argument("--optimizers", nargs="*", default=list(config.OPTIMIZERS))
    ap.add_argument("--smoke", action="store_true", help="tiny budget, 2 seeds, results_smoke/")
    args = ap.parse_args()

    results = config.results_dir(args.smoke)
    search_cfg = config.SMOKE_SEARCH if args.smoke else config.SearchConfig()
    seeds = config.SMOKE_SEEDS if args.smoke else config.SEARCH_SEEDS
    data = prepare_dataset(args.dataset)
    run_search_experiment(data, args.optimizers, seeds, results, search_cfg,
                          n_workers=args.workers, lgbm_threads=args.threads)


if __name__ == "__main__":
    main()
