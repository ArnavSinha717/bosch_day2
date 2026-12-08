# Trained models

Written by the Day 2 pipeline (`lp2/`). Every file here is reproducible with the commands in the top README.

| Path | What | Written by |
|---|---|---|
| `final_<system>_<model>_H<min>.pkl` | Final deployable LightGBM models (M5s, M6) for each horizon, trained on all labelled data | `lp2.serve train` |
| `final_transfer_bgl_to_thunderbird_*.pkl` | M5s trained on BGL for use on Thunderbird | `lp2.serve train` |
| `folds/<system>_M5s_lgbm_US_H<min>_f<k>.pkl` | One M5s model per rolling-origin fold, with its PCA, Platt calibrator and validation thresholds. The dashboard's forecasts and explanations use these. | `lp2.uidata folds` |
| `indomain_bgl/`, `cross_*/` | LightGBM boosters (text format) per model, horizon and seed | `lp2.experiments indomain / cross` |
| `scores_rolling*_<system>_H<min>.npz` | Out-of-sample scores of every model on the rolling test folds (PR curves, significance tests) | `lp2.experiments rolling*`, `lp2.neural` |
| `scores_cross_*`, `scores_indomain_*` | Scores of the transfer and in-domain experiments | `lp2.experiments` |
| `detect_<system>.npz` | Per-bin test scores of the anomaly detectors D0–D6 | `lp2.detect` |

The GRU and cross-attention (transformer) models were trained per fold and kept in memory; only their scores are
saved (in `scores_rolling*`). The pickles load with the pinned versions in `requirements-serve.txt`.
