# Multi-Plant Monthly Hydropower Generation Forecasting

Code and results for the paper *Multi-Plant Monthly Hydropower Generation Forecasting: Stacked Ensembles, Plant-Wise Error, Explainability, and Calibrated Prediction Intervals*.

The study forecasts monthly generation one month ahead for 1,492 hydropower plants in 46 U.S. states, using 375,896 plant-month records from 2002 to 2022. Six models are trained and combined by non-negative least squares (NNLS).

![Framework](n2.png)

## Main results

Test period 2021–2022. Training used 2002–2018 and validation 2019–2020.

| Model | MAE (MWh) | RMSE (MWh) | R² | WAPE (%) |
|---|---|---|---|---|
| Persistence | 3,288.6 | 19,752.7 | 0.9332 | 23.4 |
| Seasonal-naïve | 3,947.0 | 17,597.5 | 0.9470 | 28.1 |
| Random Forest | 2,630.9 | 13,818.7 | 0.9673 | 18.8 |
| XGBoost | 3,018.0 | 15,540.1 | 0.9586 | 21.5 |
| LightGBM | 3,120.6 | 17,765.8 | 0.9459 | 22.2 |
| LSTM | 2,554.2 | 14,307.6 | 0.9649 | 18.2 |
| GRU | 2,568.7 | 14,739.9 | 0.9628 | 18.3 |
| CNN-LSTM | 2,589.8 | 13,861.6 | 0.9671 | 18.5 |
| **NNLS ensemble** | **2,528.1** | **13,404.7** | **0.9692** | **18.0** |

- Ensemble weights: Random Forest 0.668, GRU 0.237, XGBoost 0.094. The other three models get zero.
- On plants absent from training, the MAE of the ensemble rises by 12% and that of GRU by 2.5%.
- Nominal 90% conformal intervals with scaled width cover 86.9% of test months.
- The pooled R² mainly reflects differences in plant size. The median R² within single plants is 0.41.

![Accuracy](n3.png)

## Data

The study uses [RectifHyd](https://doi.org/10.5281/zenodo.11584567) version 1.3 (Turner, Voisin, Nelson and Bracken). It is not copied here. About 91% of the target values are rectified estimates and not metered generation.

Three files are too large for the repository and are attached to its [release](https://github.com/vinuthna01/hydropower-forecasting/releases): `MODELS.zip` (trained models), `PREDICATIONS.zip` (model predictions and the prepared dataset) and `RESULTS.zip` (first result files).

## Setup

```bash
git clone https://github.com/vinuthna01/hydropower-forecasting.git
cd hydropower-forecasting
pip install -r requirements.txt
```

Download the three zip files of the release into this folder, then run this once:

```bash
python setup_folders.py
```

It moves the result files to `res` and the figures to `b`, and unpacks the zip files to `data`, where the scripts expect them.

Run every script from the top folder. The random seed is 42.

## Scripts

| Script | Purpose | In the paper |
|---|---|---|
| `original_training.py` | original Colab notebook: cleaning, features, tree models, first networks. Needs `RectifHyd_v1.3.csv` | Sections 3, 4 |
| `1_feature_ablation.py` | feature sets E1 to E5 | Table XI |
| `2_rolling_origin_stacking.py` | out-of-fold forecasts of the tree models | Section 5.4 |
| `3_unseen_plants.py` | five-fold test, tree models | Section 5.7 |
| `4_tree_normalization.py` | plant-wise normalization of tree models | Section 5.2 |
| `5_train_networks.py cnnlstm:orig cnnlstm:glob cnnlstm:norm lstm:norm gru:norm` | corrected networks | Tables IX, X |
| `6_network_folds.py gru unseen roll` | GRU for unseen plants and for 2016 to 2018 | Sections 5.4, 5.7 |
| `7_main_analysis.py` | accuracy, ensemble ablation, plant size, season | Tables IX, XII, XIV |
| `8_bootstrap_tests.py` | significance tests | Table XIII |
| `9_unseen_plants_ensemble.py` | ensemble on unseen plants | Section 5.7 |
| `10_prediction_intervals.py` | prediction intervals | Table XV |
| `11_shap_trees.py 0`, then `11_shap_trees.py 1` | SHAP, Random Forest and XGBoost | Fig. 5, 6 |
| `12_shap_gru.py` | SHAP, GRU | Fig. 5, 6 |
| `13a`, `13b`, `13c` | figures, saved in `b` | Fig. 2 to 8 |
| `14_cleaning_and_reproduction.py`, `14_dropout_check.py` | cleaning counts and check of the first LSTM | Sections 3.2, 4.6 |

`common.py`, `load.py` and `nn.py` hold shared functions. The `.csv`, `.npz` and `.keras` files are the outputs used in the paper, so the tables can be checked without retraining. Scripts 5 and 6 skip a run whose output file exists; delete the file to train again. Training all networks takes about three hours on two CPU cores.

## Note on `original_training.py`

This file holds two runs one after the other. The first run uses only the RectifHyd estimates (374,610 records). The second run starts where `RectifHyd_v1.3.csv` is loaded again (line 2666). It uses the source recommended by the dataset for each record and gives the 375,896 records of the paper. The paper uses only the second run. The file is an export from Colab, so run it as a notebook: lines that begin with `!` do not work in plain Python.

## Note on the first network configuration

In `original_training.py` the 24-month input window of the networks ends one month too early, so they do not receive the generation of the latest month. `nn.seqs(D, 0)` reproduces that window and `nn.seqs(D, 1)` gives the corrected one. The paper uses the corrected networks and reports both versions in Table X.

## AI use

The scripts numbered 1 to 14 and their shared files were written with Claude (Anthropic) and run on the authors' data. `original_training.py` is the authors' own notebook.
