# Masked self-supervised EEG representation learning
AI-assisted research portfolio experiment, completed on Kaggle GPU (29 December 2026). This is not a clinical or deployment claim.

## Question
Does masked temporal reconstruction pretraining improve frozen linear-probe motor imagery classification for previously unseen participants compared with the same randomly initialized encoder?

## Protocol
Reuse public PhysioNet EEGMMIDB v1.0.0 (https://physionet.org/content/eegmmidb/1.0.0/, DOI 10.13026/C28G6P) runs 4, 8, 12, 64 channels at 160 Hz, 0.5–3.5 s epochs and 4–40 Hz filtering. Same outer GroupKFold as Project 1. Separate fold-level fit/validation participants, no held-out test participants enter SSL, scaling, model selection, or probe fitting. Mask approximately 40% of temporal patches (30 samples, 16 patches, six masked per sample); train reconstruction MSE on masked elements only. Select checkpoint by masked reconstruction MSE on validation participants using fixed masks. Compare identical randomly initialized and pretrained frozen 128-dimensional pooled representations with logistic regression using the same 10%, 25%, 100% class-stratified training trials; this is label efficiency by trials, not by labeled subjects. No post-hoc tuning on test folds. Report BA, macro F1 and ROC-AUC, fold IDs, epoch histories and parameter counts. Single-seed exploratory evaluation; the synthetic smoke test checks mechanics only. Real EEG benchmark is complete.

## Reproduce
Install requirements, then run python test_ssl.py (synthetic smoke only); python ssl_benchmark.py --subjects 109 --folds 5 --epochs 12. Code uses MNE and public source download. No raw EEG, credentials.

## Real EEG results
106 eligible participants, 4,768 trials (2,406 left and 2,362 right), with 5 participant-disjoint outer folds identical to Project 1. Three incompatible subjects excluded there. 12 epochs per fold, seed 2026; encoder 33,312 parameters, autoencoder 66,176 parameters. All test subjects occur once; all 30 fold results, matching CSV and JSON, and 60 epoch histories were checked. Table: mean +/- sample SD in percentage points across five folds.

| Frozen encoder | Label fraction (trials) | Balanced accuracy | Macro F1 | ROC AUC |
|---|---:|---:|---:|---:|
| SSL | 10% | 48.96 +/- 1.74 | 48.87 +/- 1.68 | 48.83 +/- 2.19 |
| SSL | 25% | 49.46 +/- 2.51 | 49.35 +/- 2.45 | 49.41 +/- 2.32 |
| SSL | 100% | 49.90 +/- 2.21 | 49.83 +/- 2.26 | 50.74 +/- 2.17 |
| Random | 10% | 49.70 +/- 1.57 | 49.66 +/- 1.56 | 50.16 +/- 1.39 |
| Random | 25% | 49.77 +/- 1.35 | 49.76 +/- 1.35 | 49.47 +/- 1.74 |
| Random | 100% | 50.11 +/- 1.54 | 50.08 +/- 1.52 | 50.50 +/- 1.25 |

Best masked validation MSE by fold: 0.9773, 0.9644, 1.0916, 0.8047, 0.7819. Best epochs: 12, 11, 11, 12, 12.

Interpretation: this specific masked reconstruction and frozen mean/std pooling protocol did not improve balanced accuracy over the identically initialized random frozen control at any label fraction. Both probes are near binary chance (50%). The full-label SSL AUC is slightly higher, but this is not evidence of a meaningful gain. This negative result is informative: temporal reconstruction and pooled latent statistics may not preserve motor imagery discrimination; supervised adaptation and alternative objectives are future work, not demonstrated results. The random control is not a supervised trained encoder. Project 1's supervised CNN is a separate benchmark. No external dataset, clinical validation, statistical significance test or repeated-seed robustness claim.

Recorded experiment outputs (repository root): ssl_evaluation.json and ssl_fold_metrics.csv.

## Development and scope
This exploratory portfolio project was developed with AI assistance. The recorded results are from actual Kaggle runs; reproduction requires downloading the cited public dataset through the supplied code. Source code and evaluation artifacts are provided for review; datasets and model checkpoints are not distributed here.
