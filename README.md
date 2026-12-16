# DMS-XAI

Surrogate-Assisted Quantum-Inspired Feature Optimization for Lightweight Intrusion Detection in Resource-Constrained IoT Networks

This repository accompanies the revised manuscript. It contains the seven-method, 30-seed search experiment and the separate frozen seed-42 reference, paired surrogate audit and physical Raspberry Pi 3 experiments.

## Which records correspond to the revised paper?

| Manuscript evidence | Location |
|---|---|
| Tables 4–5: search fitness, timing, stability (420 runs) | `extended_30seed/archived_results/search/` and `extended_30seed/archived_results/tables/search_comparison_*.csv` |
| Tables 6–10: validation and external-test results | `extended_30seed/manuscript_results/` (recomputed from archived rows), and `reference/external/` (frozen reference models) |
| Table 11: paired surrogate audit, 30 candidates per dataset | `reference/proxy/paired_candidate_runs.csv`, `paired_candidate_summary.csv` |
| Figures 6–7: seed-42 TreeSHAP | `reference/external/*_SHAP_beeswarm.png`, `*_SHAP_importance.csv` |
| Tables 12–15 and Figures 8–9: physical hardware | `reference/edge/` (raw measurements, OML power, analysis, figures) |

The earlier four-method, ten-seed search under `reference/search/` and `reference/downstream/` is retained as historical reference material. It must not be pooled with the extended search. The root `run.py` implements that reference workflow, not the seven-method experiment. See [REFERENCE_PROTOCOL.md](REFERENCE_PROTOCOL.md).

The extended experiment uses 25 candidates and 40 population evaluations per run, including initialization, for 1,000 proposals per run. The seven methods are QBPSO, BPSO, GA, GWO, WOA, DE and random search. There are 30 seeds per dataset (42 + 10i, i = 0,...,29), giving 420 runs and 420,000 proposals. Cached and penalized candidates count toward the budget. The split and resampling seed is 42. The search and LightGBM proxy share the run seed; stacking uses seed 42.

The final manuscript reports trapezoidal PR-AUC. The original extended notebooks also compute average precision (AP), and some of their historical summaries use AP under the name `PR_AUC`. The manuscript reporting script explicitly uses `val_PR_AUC_trapz` and `test_PR_AUC_trapz`. The separate reference audit and seed-42 SHAP results are retained in `reference/`. The consensus subset and additional diagnostic experiments in the extended notebooks are exploratory and are not the frozen deployment models.

## Verify archived results

From the repository root, with Python and the dependencies installed:

```bash
python -m pip install -r requirements.txt
python tests/check_reference.py
python extended_30seed/tests/test_optimizer_budget.py
python extended_30seed/scripts/report_manuscript.py --output extended_30seed/recomputed
```

These commands verify reference provenance and recompute the hardware summaries and the extended manuscript tables from recorded results. They do not retrain the classifiers or repeat measurements on hardware. See [extended_30seed/README.md](extended_30seed/README.md) for rerunning the seven-method search and downstream notebooks.

## Data and edge deployment

NSL-KDD and UNSW-NB15 are available from their respective providers. Raw datasets, prepared joblib matrices and model binaries are excluded. See the reference and extended workflow documents for input paths, original partition hashes and the row-count convention for the local UNSW-NB15 filenames. The C++ inference code, physical measurements and analysis scripts are under `edge/` and `reference/edge/`. The hardware experiment measures inference on pre-encoded features on one Raspberry Pi 3; it does not measure live feature extraction or streaming memory.

## Archive provenance

`SHA256SUMS` lists the files in this release. `SHA256SUMS_REFERENCE_ORIGINAL.txt` preserves the original reference-package checksums. Its former `README.md` is now `REFERENCE_PROTOCOL.md`; the original `.gitignore` and `.gitattributes` were updated for the combined layout. The recorded reference results and their embedded provenance manifests are unchanged.

## Citation

Please cite the accompanying article when published.
