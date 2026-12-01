# Detecting Fraudulent Bank Account Openings

**A Comparative Study of Machine Learning Models, with Drift-Aware and Cost-Aware Evaluation on the BAF Dataset**

Machine Learning course project, The University of Lahore.
Student: Bisma Fiaz

## Problem
Predict whether a new online bank account application is **fraudulent** or **legitimate**, using only the
information available when the application is made. Target column: `fraud_bool` (1 = fraud, 0 = legitimate).
This is binary classification on highly imbalanced data (1.10% fraud) that changes over time (8 months).

## Dataset
Bank Account Fraud (BAF) Dataset Suite, NeurIPS 2022, `Base.csv` only (1,000,000 rows, 31 features + target).
The dataset is **not stored in this repository** (Base.csv is about 200 MB, above GitHub's 100 MB file limit).
The notebook downloads it automatically from Kaggle with `kagglehub`:
https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022

## How to run
1. Open `ML_Project.ipynb` in Google Colab (recommended) or Jupyter.
2. Install the libraries if needed: `pip install -r requirements.txt`
3. Run all cells (Runtime → Run all). The notebook downloads `Base.csv` from Kaggle automatically with `kagglehub`.
4. Full run time: about 45–60 minutes in Google Colab. Graphs and result tables are saved in `figures/`.

## Notebook structure
| Part | Content |
|---|---|
| 1 | Problem definition and data understanding |
| 2 | Exploratory Data Analysis (11 graphs) |
| 3 | Preprocessing (hidden missing values, `is_missing` flags, one-hot encoding, RobustScaler) and two splits: random 70/30 stratified + time-based (months 0–5 / 6–7) |
| 4 | Dummy baseline + 6 models: Logistic Regression, Naive Bayes, Decision Tree, Random Forest, XGBoost, LightGBM |
| 5 | Hyperparameter tuning, ROC/PR curves, threshold at 5% FPR, drift test, cost analysis |
| 6 | Feature importance (gain, permutation, SHAP), fairness by age, final answers |

## Main results
- Best model: **LightGBM (tuned)**, test PR-AUC 0.166 (baseline 0.011) and about 55% of fraud caught at a 5% false positive rate.
- Under drift (train on past months, test on later months) the model's ranking stays strong (recall at 5% FPR 0.554 → 0.549), but the threshold shifts (real FPR 5.31% instead of 5%).
- Most important features: device_os, housing_status, has_other_cards, name_email_similarity, phone_home_valid, keep_alive_session, and the engineered `prev_address_months_count_is_missing` flag.
- Fairness: honest applicants aged 50+ are wrongly flagged 3.3x more often than younger ones (predictive equality ratio 0.30).

## Repository contents
| Path | Content |
|---|---|
| `ML_Project.ipynb` | Complete notebook (Parts 1–6) with outputs |
| `figures/` | All 23 graphs produced by the notebook |
| `results/` | Result tables (CSV) and best hyperparameters (JSON) |
| `model/` | Final tuned LightGBM pipeline (`joblib`) |
| `requirements.txt` | Python libraries |

## Reproducibility
All random steps use `random_state = 42`. All preprocessing is fitted on training data only (no data leakage).
