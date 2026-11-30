# RIAWELC, GPU baseline, 3 seeds (2026-11-29/30)

Transcribed by hand from the training output in Google Colab (Tesla T4). The run directories
themselves (`config.yaml`, `provenance.json`, `history.csv`, ...) were on the Colab VM and are
**not** in this repository; the numbers below are copied from the printed `results_test.md` and
epoch log. Source of truth for the coursework tables: `coursework/gpu_results.py`.

Config: `configs/experiment/riawelc_baseline.yaml` (ResNet-34/ImageNet, full train 15,560 patches,
batch 16, AdamW 3e-4, early stop on val macro-F1, patience 7), MC Dropout T=20, threshold 0.5,
data_version `2c33eedecb1697b9`.

| seed | run dir (Colab) | stop epoch / best | macro recall | macro F1 | crack | porosity | lack of penetration |
|---|---|---|---|---|---|---|---|
| 42 | riawelc_baseline_20261129-203039 | 16 / 9 | 70.1 | 0.708 | 88.5 (83.8–91.7) | 97.1 (94.7–98.9) | 24.8 (4.8–52.1) |
| 1 | riawelc_baseline_20261130-080339 | 13 / 6 | 77.8 | 0.792 | 91.0 (84.1–95.3) | 99.8 (99.4–100.0) | 42.7 (17.0–63.8) |
| 2 | riawelc_baseline_20261130-082425 | 15 / 8 | 61.3 | 0.667 | 61.4 (54.3–75.5) | 99.6 (99.1–99.9) | 22.9 (2.7–48.5) |

seed 42 was run twice on separate VMs and gave identical per-epoch val metrics and test metrics
(deterministic training). The repeat is not counted as a second sample.

Mean ± SD (n=3): macro recall 69.7 ± 8.3, macro F1 0.72 ± 0.06, crack 80.3 ± 16.4,
porosity 98.8 ± 1.5, lack of penetration 30.1 ± 10.9.

Referral (test), area under curve model / random / oracle: seed 42 0.875/0.875/0.925,
seed 1 0.903/0.910/0.949, seed 2 0.846/0.826/0.897. Model minus random: 0.000, -0.007, +0.020.

Error-detection AUROC (predictive entropy / max_prob / mutual information):
seed 42 0.704/0.701/0.620; seed 1 0.890/0.871/0.736; seed 2 0.892/0.882/0.568.
The uncertainty-score selection on val (docs/UNCERTAINTY_SELECTION.md) was **not** repeated for these models.
