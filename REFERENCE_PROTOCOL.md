# DMS-XAI

**Surrogate-Assisted Quantum-Inspired Feature Optimization for Lightweight Intrusion Detection in Resource-Constrained IoT Networks**

DMS-XAI combines surrogate-assisted feature selection, a heterogeneous stacking classifier and feature attribution for binary network intrusion detection. This repository contains the experimental implementation, recorded results on NSL-KDD and UNSW-NB15, and a portable C++ inference implementation evaluated on a physical Raspberry Pi 3 Model B.

## Repository structure

| Path | Contents |
| --- | --- |
| `src/prepare.py` | Development split, categorical encoding and training-only SMOTENC–Tomek resampling |
| `src/search.py` | QBPSO, BPSO, GA and threshold-GWO; equal-proposal comparisons, stability and paired tests |
| `src/downstream.py` | Stacking validation of the 80 optimizer finalists |
| `src/proxy.py` | Paired surrogate/stacking cost and ranking evaluation |
| `src/validation_statistics.py` | Paired downstream tests and finalist rank agreement |
| `src/external.py` | Fixed seed-42 external evaluation and separate XGBoost SHAP analysis |
| `edge/` | Model export, C++ inference, hardware benchmark and energy analysis |
| `reference/` | Recorded experimental outputs, manifests and physical power measurements |
| `tests/` | Reference integrity and synthetic implementation checks |
| `run.py` | Experiment entry point |

## Environment

The recorded software experiments used Python 3.13.9 on 64-bit Windows 11, with the principal package versions listed in `requirements.txt`. Platform-specific timing and resampling differences are possible. The manifests record software versions and development matrix fingerprints. The original run records are distinct from newly generated results; a fresh run is not a byte-for-byte reproduction of archived timings or serialized models.

```bash
python -m pip install -r requirements.txt
```

The training environment requires substantial memory and CPU resources. The search comprises 80 runs and up to 80,000 candidate proposals, followed by stacking evaluations. The C++ inference runtime requires a little-endian Linux host, a C++14 compiler and Python 3 for the control-load markers; the Python training libraries are not needed on the edge device.

## Data

The datasets are distributed by their respective providers and are not redistributed here.

- NSL-KDD: [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/nsl.html). The experimental text files were obtained from the [NSL_KDD mirror](https://github.com/defcom17/NSL_KDD).
- UNSW-NB15: [UNSW Research](https://research.unsw.edu.au/projects/unsw-nb15-dataset).

The input layout for the default working directory is:

```text
work/data/
  KDDTrain+.txt
  KDDTest+.txt
  UNSW_NB15_testing-set.csv
  UNSW_NB15_training-set.csv
```

| Dataset | Development partition | External evaluation partition | Predictors |
| --- | --- | --- | ---: |
| NSL-KDD | `KDDTrain+.txt` (125,973 rows) | `KDDTest+.txt` (22,544 rows) | 41 |
| UNSW-NB15 | `UNSW_NB15_testing-set.csv` (175,341 rows) | `UNSW_NB15_training-set.csv` (82,332 rows) | 42 |

The UNSW-NB15 roles follow the experimental protocol and reverse the conventional filename-based assignment. The development partitions are stratified into 80% optimization-training and 20% validation with seed 42. Encoders and resampling are fitted on optimization-training only. The NSL-KDD difficulty field and UNSW-NB15 ID and attack-category fields are excluded. External evaluation uses the frozen selection and threshold; these benchmark partitions were also examined in earlier experiments and are not newly collected, independent test data.

## Software experiments

Commands are run from the repository root. `--workdir` selects a separate experimental directory; all generated data, fitted models and results remain there. For a fresh working directory with the dataset layout above:

```bash
python run.py prepare
python run.py search
python run.py downstream
python run.py proxy
python run.py external
python run.py export
```

`python run.py all` runs the same sequence. The stages record provenance and reject incompatible cached records. A new working directory is required for a different configuration. Joblib serialization is used only for locally generated artifacts; loading untrusted serialized files is unsafe.

The search uses ten optimizer seeds (42, 7, 17, 29, 53, 67, 79, 97, 113, 131), 25 particles or population members and 40 iterations. All methods have 1,000 proposals per run, not necessarily equal numbers of valid surrogate fits. The proxy and stacking seeds are fixed at 42. The fitness is `0.92 × trapezoidal PR-AUC + 0.06 × (1 − k/d) + 0.015 × I(6 ≤ k ≤ 10)`; fewer than six features receive zero fitness. The target range is a bonus, not an upper hard constraint.

The stack comprises XGBoost, CatBoost and LightGBM with logistic regression on five-fold out-of-fold probabilities. External evaluation uses all predictors, six mutual-information features and the seed-42 subsets of the four search methods. Classification thresholds maximize validation F1. SHAP values describe a separate XGBoost model fitted on the QBPSO subset and are calculated on 5,000 external rows without replacement; they do not describe the entire stacking classifier.

### Archived experiment records

`reference/search`, `reference/downstream`, `reference/proxy` and `reference/external` contain the recorded outputs and provenance manifests. Earlier diagnostic data in the search archive document the transition to the final frozen development baseline. Historical records are not overwritten by the workflow.

An optional path uses archived search records in a separate working directory:

```bash
python run.py prepare --workdir work_reference
python run.py reference-search --workdir work_reference
python run.py downstream --workdir work_reference
python run.py proxy --workdir work_reference
python run.py external --workdir work_reference
```

The same data layout applies under `work_reference/data`. Archived search reuse requires an exact development fingerprint match. `reference-validation` is an alternative to `reference-search` that imports all three archived validation stages (`search`, `downstream`, `proxy`) into an empty stage layout for subsequent external evaluation. Strict validation-score checks can reject differences across software or hardware environments. Recorded output hashes are historical provenance, not expected hashes for fresh runs.

The downstream paired tests and finalist rank-agreement diagnostics can also be computed directly from the archived records:

```bash
python src/validation_statistics.py reference/search reference/downstream work/validation_statistics
```

## Physical edge evaluation

The export stage produces `work/DMS_XAI_EDGE_PAYLOAD.zip`, containing the six model configurations (all predictors, MI6 and QBPSO for each dataset), portable tree parameters, pre-encoded evaluation matrices, reference probabilities, the C++ inference program and a SHA-256 manifest. The original locally trained model binaries and payloads are not included in the repository; the workflow generates them from the data.

The C++ implementation uses the learned tree decisions and leaf values, logistic-regression coefficients and frozen decision thresholds. It performs no training. Each configuration must pass full external-set equivalence: zero class mismatches, maximum absolute base probability error at most 2e-6, and maximum absolute stacking probability error at most 5e-6.

The benchmark was performed on one Raspberry Pi 3 Model B (four Cortex-A53 cores, ARMv7 32-bit Linux, 857 MiB visible memory, GCC 9.3.0), hosted by FIT IoT-LAB. The power measurement profile uses DC current, voltage and power monitoring, period 8244 and average 4. The recorded sampling interval was approximately 65.35 ms. The hardware protocol uses a single inference thread, pre-encoded test records, a warmup before measurement, 30-second active windows and ten rounds with rotating configuration order.

Official platform documentation: [FIT IoT-LAB](https://www.iot-lab.info/docs/).

After extraction of the payload on a reserved Linux device with physical power monitoring enabled, the benchmark entry points are:

```bash
sha256sum -c SHA256SUMS
bash run_edge.sh pilot
bash run_edge.sh full
```

The full benchmark produces a timestamped `results_full_*` directory. For energy analysis, the corresponding complete OML consumption log must reside in that directory. The analysis code is run on the workstation:

```bash
python edge/analyze_full.py reference/edge/raw work/edge_analysis
```

This command analyzes the included historical full run without a device reservation. The same command accepts a newly generated full-run directory as its first argument. `python run.py reference-energy` is the equivalent convenience entry point. Energy is obtained by piecewise linear integration of physical board-level power over each active window. Clock markers and a ±250 ms shift sensitivity analysis characterize temporal alignment; they do not constitute an independent clock calibration. `edge/analyze_power.py` also supports a separately established clock offset and uncertainty for individual runs.

The reported peak RSS includes model storage, input/reference buffers and process overhead. Model-file size and model-loaded RSS are separately recorded. The runtime measures pre-encoded inference, not raw packet capture or feature extraction. Energy is gross board-level consumption; CPU utilization is normalized to one core. Repeated runs characterize one physical device and do not constitute independent device replication.

## Result verification

```bash
python tests/check_reference.py
python tests/smoke_test.py
```

The first command checks archived cross-stage hashes, counts and energy reanalysis. The second exercises the search, stacking and C++ inference implementation on synthetic data and requires the recorded training dependencies and a Linux C++ compiler. `python tests/smoke_test.py --runtime-only` uses a synthetic export fixture to exercise the C++ runtime without the scikit-learn stacking cross-validation API.

The archived edge results are under `reference/edge/raw` and `reference/edge/analysis`. The compiled executable is not distributed; its recorded hash is retained. The hardware serial number is omitted from the shared hardware record. Full energy reanalysis reproduces the recorded per-run and summary values subject to floating-point precision.
