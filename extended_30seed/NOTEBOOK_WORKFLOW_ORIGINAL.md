# DMS-XAI — Surrogate-Assisted Quantum-Inspired Feature Optimization for Lightweight Intrusion Detection

Reproducible code for the manuscript *"Surrogate-Assisted Quantum-Inspired Feature
Optimization for Lightweight Intrusion Detection in Resource-Constrained IoT Networks"*.

The pipeline selects a compact subset of traffic features with a quantum-behaved binary
particle swarm optimizer (QBPSO) whose candidate subsets are scored by a LightGBM proxy,
trains a stacking ensemble (XGBoost + CatBoost + LightGBM → logistic regression) on the
selected features, and explains the selected features with TreeSHAP. This version adds
30-seed robustness analysis, a controlled comparison with six other search strategies,
proxy-fidelity analysis and CPU runtime profiling.

## Protocol

| Step | What happens | Data used |
|---|---|---|
| Split | stratified 80/20 split of the development partition (seed 42) | development |
| Encoding | ordinal encoding of categorical attributes, unknown → −1 | fitted on optimisation-train only |
| Balancing | SMOTENC + Tomek links | optimisation-train only |
| Search | QBPSO (and comparators), fitness = 0.92·PR-AUC + 0.06·(1 − k/D) + 0.015·[6 ≤ k ≤ 10]; k < 6 → 0 | proxy trained on optimisation-train, scored on validation |
| Final subset | pre-specified rule over 30 QBPSO runs (default: consensus by selection frequency) | validation-derived only |
| Threshold | F1-maximising threshold | validation |
| Evaluation | one pass over the locked external test | KDDTest+ / UNSW-NB15 test partition |

Every optimizer uses the same objective, the same initial population for a given seed and
exactly 25 × 40 = 1000 objective calls. Reported PR-AUC values are average precision.

## Data

* **NSL-KDD** (KDDTrain+, KDDTest+) — downloaded automatically into `data/nsl_kdd/`.
  Original source: Canadian Institute for Cybersecurity, <https://www.unb.ca/cic/datasets/nsl.html>.
* **UNSW-NB15** — download the official partition (`UNSW_NB15_training-set.csv`,
  `UNSW_NB15_testing-set.csv`) from <https://research.unsw.edu.au/projects/unsw-nb15-dataset>
  and place both files in `data/unsw_nb15/`. The partition with 175,341 records is used for
  development and the one with 82,332 records as the external test; roles are resolved by
  row count because some public copies swap the file names.

The datasets are not redistributed in this repository.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11–3.13. All models run on CPU; no GPU is used.

## Running

Open the notebooks in order (`jupyter lab notebooks/`). Each has a `SMOKE` switch in its
first cell: `SMOKE = True` runs a tiny version end-to-end in minutes and writes to
`results_smoke/`; `SMOKE = False` runs the full experiments and writes to `results/`.

| Notebook | Purpose | Full-run time (8–16-core CPU) |
|---|---|---|
| 00 | environment report, data preparation, smoke test | 5–15 min |
| 01 | reproduction check of the submitted seed-42 run | 15–30 min |
| 02 | 7 optimizers × 30 seeds × 2 datasets (resumable) | hours to ~1.5 days |
| 03 | search statistics, stability, convergence; freezes the final subset (validation only) | minutes |
| 04 | external-test evaluation: controlled comparison, per-optimizer distribution, validation–test alignment | 1–3 h |
| 05 | surrogate fidelity (proxy vs. full stacking ranking, cost) | 1–3 h |
| 06 | stacking seed stability (validation and test), CPU runtime profile | 20–40 min |
| 07 | TreeSHAP of the final subset | minutes |
| 08 | full-feature baseline classifiers (RBF-SVM optional, slow) | 1–4 h |
| 09 | collects all tables and writes `results/MANUSCRIPT_NUMBERS.md` | seconds |

The long search can also be run from a terminal (resumable):

```bash
python scripts/run_search.py --dataset nsl_kdd   --workers 4 --threads 4
python scripts/run_search.py --dataset unsw_nb15 --workers 4 --threads 4
```

Keep `workers × threads ≤ physical cores` and use the same setting throughout one experiment.

## Repository layout

```
dmsxai/        package: data, preprocessing, objective, optimizers, evaluation,
               statistics, stability, fidelity, SHAP, plotting, profiling
notebooks/     00–09, run in order
scripts/       run_search.py (terminal runner)
data/          raw data (not tracked)
cache/         prepared datasets (not tracked)
results/       CSV tables, JSON summaries, SVG/PNG figures
```

## Determinism

Seeds are fixed for the data partition, SMOTENC, every optimizer run, every model and the
SHAP sample. LightGBM, XGBoost, CatBoost and the nearest-neighbour search inside SMOTENC can
differ in the last floating-point digits across operating systems, compilers and thread
counts; such differences can change which of several near-equal subsets an optimizer
returns. This is why results are reported over 30 independent runs rather than one seed.

## License

MIT — see `LICENSE`.

## Citation

Please cite the article once published (DOI to be added).
