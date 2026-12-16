# Extended seven-method search (30 seeds)

This directory preserves the original extended experiment implementation and archived observations. It is separate from the root reference workflow. All 420 search runs, the 408 distinct finalist evaluations, random six-feature baselines and intermediate exploratory records are included.

## Install and run

Use the recorded Python 3.13.9 environment where possible. From this directory:

```bash
python -m pip install -r requirements.txt
python scripts/run_search.py --dataset nsl_kdd --workers 1 --threads -1
python scripts/run_search.py --dataset unsw_nb15 --workers 1 --threads -1
```

The full search is computationally expensive. `--smoke` uses a small budget and separate `results_smoke/` directory. Open notebooks 00–09 in order for the original extended experiment workflow. Notebook 02 may be skipped after completing both CLI searches. Fresh outputs go to `results/`; archived CSV and JSON records are isolated in `archived_results/` and are not modified by a fresh run. For more details see `NOTEBOOK_WORKFLOW_ORIGINAL.md`, which documents the historical workflow rather than the final paper.

Raw input files are not included. Notebook 00 downloads NSL-KDD; obtain UNSW-NB15 from its provider and place the CSV files in `data/unsw_nb15/`. The recorded data hashes and partition counts are in `archived_results/data_preparation.json`. The local UNSW-NB15 filenames are reversed relative to the conventional names for the 175,341 and 82,332 row partitions. Roles are resolved by row count.

## Reproduce manuscript summaries without model training

```bash
python scripts/report_manuscript.py --output recomputed
```

`manuscript_results/` contains the outputs of this script for the supplied archive. The script uses trapezoidal PR-AUC for all manuscript summaries, rather than AP, and the frozen seed-42 reference records for the full, MI6 and QBPSO reference rows. The random-six rows are reconstructed from the 30 original random-subset seeds and archived evaluations. It recomputes paired tests and subset stability. `python tests/test_optimizer_budget.py` checks all seven optimizers on a synthetic objective without training a classifier.

## Scope of archived material

The original notebooks, CSVs and figures include exploratory consensus selection, AP summaries, a 160-candidate fidelity experiment, workstation profiling and alternative classifiers. Their results are not substituted for the final manuscript's seed-42 SHAP, 30-candidate proxy audit or physical edge experiment; these are in the root `reference/` archive. Original exploratory summary files are retained for provenance, including `archived_results/MANUSCRIPT_NUMBERS.md`. They are not the final manuscript numbers. Notebook outputs and local executable paths in environment snapshots were removed for public distribution. Training and optimizer source code is unchanged.

The extended implementation is distributed under the supplied MIT license in this directory.
