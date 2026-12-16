# Key numbers for the revised manuscript

- Hardware (Section 4.1): Intel(R) Core(TM) Ultra 9 275HX, 24C/24T, 31.4 GB RAM, Windows 11 (10.0.26300), Python 3.13.9; CPU only, no GPU.

## NSL-KDD
- Final subset (consensus; top-6 features by selection frequency (k = modal subset size)): service, src_bytes, hot, dst_host_same_srv_rate, dst_host_diff_srv_rate, dst_host_serror_rate (k = 6; returned exactly by 0/30 QBPSO runs; subset sizes {'6': 30}).
- Search objective: Friedman χ² = 147.07, p = 3.22e-29; mean ranks: GA 1.83, QBPSO 2.33, GWO 2.87, DE 3.07, BPSO 5.30, WOA 5.60, RandomSearch 7.00.
  - QBPSO: fitness 0.985995 ± 0.000270, QBPSO W/T/L –, Holm p nan, stability 0.298 [0.233, 0.364]
  - BPSO: fitness 0.983987 ± 0.000923, QBPSO W/T/L 30/0/0, Holm p 0.0000, stability 0.125 [0.095, 0.156]
  - GA: fitness 0.986107 ± 0.000057, QBPSO W/T/L 13/0/17, Holm p 0.2097, stability 0.361 [0.309, 0.414]
  - GWO: fitness 0.985963 ± 0.000235, QBPSO W/T/L 18/0/12, Holm p 0.3962, stability 0.275 [0.234, 0.315]
  - WOA: fitness 0.982717 ± 0.003856, QBPSO W/T/L 30/0/0, Holm p 0.0000, stability 0.034 [0.011, 0.056]
  - DE: fitness 0.985972 ± 0.000188, QBPSO W/T/L 19/0/11, Holm p 0.3962, stability 0.268 [0.215, 0.321]
  - RandomSearch: fitness 0.970667 ± 0.008187, QBPSO W/T/L 30/0/0, Holm p 0.0000, stability 0.016 [-0.008, 0.040]
  - Test · All features: PR-AUC 0.9724, F1 0.8071, MCC 0.6677, Acc 0.8118
  - Test · MI top-6: PR-AUC 0.9693, F1 0.8221, MCC 0.6802, Acc 0.8229
  - Test · LightGBM-importance top-6: PR-AUC 0.9605, F1 0.7382, MCC 0.5882, Acc 0.7583
  - Test · QBPSO final (consensus): PR-AUC 0.9596, F1 0.8197, MCC 0.6812, Acc 0.8217
  - Test · QBPSO seed-42 run: PR-AUC 0.9634, F1 0.8323, MCC 0.6985, Acc 0.8326
  - Test · Random 6-subsets (n=30, mean ± SD): PR-AUC 0.8985 ± 0.0430, F1 0.7225 ± 0.0404, MCC 0.5499 ± 0.0472, Acc 0.7423 ± 0.0291
  - Test · QBPSO per-run subsets (n=30, mean ± SD): PR-AUC 0.9616 ± 0.0071, F1 0.8006 ± 0.0343, MCC 0.6551 ± 0.0411, Acc 0.8059 ± 0.0272
- Validation–test alignment: Spearman ρ (proxy val PR-AUC vs test AP) = 0.45 (p = 1e-11) over 203 distinct subsets; proxy val PR-AUC range 0.98021–0.99995.
  - Fidelity [all]: Spearman 0.98, Kendall 0.92, speed-up ×39 (0.20s vs 8.0s)
  - Fidelity [optimizer solutions]: Spearman 0.70, Kendall 0.50, speed-up ×42 (0.19s vs 7.9s)
  - Fidelity [random]: Spearman 1.00, Kendall 0.97, speed-up ×38 (0.21s vs 8.1s)

## UNSW-NB15
- Final subset (consensus; top-6 features by selection frequency (k = modal subset size)): sbytes, dbytes, sttl, smean, dmean, ct_srv_dst (k = 6; returned exactly by 0/30 QBPSO runs; subset sizes {'6': 30}).
- Search objective: Friedman χ² = 143.40, p = 1.92e-28; mean ranks: GA 1.77, QBPSO 2.57, GWO 2.70, DE 3.13, WOA 5.37, BPSO 5.53, RandomSearch 6.93.
  - QBPSO: fitness 0.981611 ± 0.000308, QBPSO W/T/L –, Holm p nan, stability 0.233 [0.179, 0.287]
  - BPSO: fitness 0.978814 ± 0.001049, QBPSO W/T/L 30/0/0, Holm p 0.0000, stability 0.074 [0.045, 0.102]
  - GA: fitness 0.981789 ± 0.000146, QBPSO W/T/L 10/0/20, Holm p 0.0228, stability 0.322 [0.273, 0.371]
  - GWO: fitness 0.981549 ± 0.000273, QBPSO W/T/L 15/0/15, Holm p 0.7151, stability 0.206 [0.175, 0.237]
  - WOA: fitness 0.978319 ± 0.002684, QBPSO W/T/L 29/0/1, Holm p 0.0000, stability 0.018 [-0.006, 0.041]
  - DE: fitness 0.981411 ± 0.000377, QBPSO W/T/L 19/0/11, Holm p 0.0994, stability 0.181 [0.138, 0.224]
  - RandomSearch: fitness 0.963827 ± 0.007840, QBPSO W/T/L 30/0/0, Holm p 0.0000, stability -0.001 [-0.019, 0.017]
  - Test · All features: PR-AUC 0.9898, F1 0.8963, MCC 0.7603, Acc 0.8743
  - Test · MI top-6: PR-AUC 0.9794, F1 0.8738, MCC 0.7052, Acc 0.8429
  - Test · LightGBM-importance top-6: PR-AUC 0.9795, F1 0.8737, MCC 0.7029, Acc 0.8451
  - Test · QBPSO final (consensus): PR-AUC 0.9829, F1 0.8808, MCC 0.7204, Acc 0.8558
  - Test · QBPSO seed-42 run: PR-AUC 0.9893, F1 0.8915, MCC 0.7494, Acc 0.8672
  - Test · Random 6-subsets (n=30, mean ± SD): PR-AUC 0.9375 ± 0.0378, F1 0.8485 ± 0.0178, MCC 0.6382 ± 0.0484, Acc 0.8076 ± 0.0253
  - Test · QBPSO per-run subsets (n=30, mean ± SD): PR-AUC 0.9835 ± 0.0033, F1 0.8813 ± 0.0057, MCC 0.7223 ± 0.0146, Acc 0.8557 ± 0.0077
- Validation–test alignment: Spearman ρ (proxy val PR-AUC vs test AP) = 0.64 (p = 1.3e-24) over 205 distinct subsets; proxy val PR-AUC range 0.98051–0.99525.
  - Fidelity [all]: Spearman 0.96, Kendall 0.85, speed-up ×39 (0.28s vs 11.0s)
  - Fidelity [optimizer solutions]: Spearman 0.46, Kendall 0.33, speed-up ×40 (0.27s vs 10.6s)
  - Fidelity [random]: Spearman 0.99, Kendall 0.91, speed-up ×39 (0.29s vs 11.3s)
