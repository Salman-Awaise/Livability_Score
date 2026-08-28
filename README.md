# Livability Score

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Paper](https://img.shields.io/badge/IJCSIT-2023-blue)](https://ijcsit.com/)

Predicts the **livability score** of a property from 13 property and location
features, and serves the model through a Streamlit app.

Published as *Predicting Livability Score*, International Journal of Computer
Science and Information Technologies, Vol. 14 (2), 2023, pp. 25–29 — Dr. Imtiyaz
Khan, Mohammed Ziyan Ahmed, Salman Awaise, Syeda Ayesha Fatima.

## Problem

Existing listing sites rank properties on general attributes like price or
walkability, which does not tell a buyer how liveable a place actually is. This
project builds a regression model that turns air quality, crime rate, traffic
density, power and water reliability, and neighbourhood review into a single
quantifiable `Habitability_score`, so planners and buyers can compare locations
on one uniform number.

## Quickstart

```bash
pip install -r requirements.txt

# Train, evaluate, and write model_1.pkl + get_a_room_rfr_250.csv
python -m livability.train

# Launch the web app
streamlit run app.py
```

The dataset ships in `data/` — 34,725 training rows and 9,205 test rows.

## Features

The model uses these 13 features, in this order:

| # | Feature | Type |
|---|---------|------|
| 0 | `Property_Type` | Categorical |
| 1 | `Property_Area` | Numeric (sq ft) |
| 2 | `Number_of_Windows` | Numeric |
| 3 | `Number_of_Doors` | Numeric |
| 4 | `Furnishing` | Categorical |
| 5 | `Frequency_of_Powercuts` | Numeric |
| 6 | `Power_Backup` | Categorical |
| 7 | `Water_Supply` | Categorical |
| 8 | `Traffic_Density_Score` | Numeric |
| 9 | `Crime_Rate` | Categorical |
| 10 | `Dust_and_Noise` | Categorical |
| 11 | `Air_Quality_Index` | Numeric |
| 12 | `Neighborhood_Review` | Numeric |

Target: **`Habitability_score`** — a continuous score, so this is a regression
problem. It ranges from 7.28 to 100 with a mean of 73.50.

## Results

Measured on a held-out 20% of the 34,725 training rows:

| Model | R² | MAE | RMSE |
|-------|-----|-----|------|
| Linear Regression | 0.5475 | 7.4192 | 9.3979 |
| **Random Forest (250 trees)** | **0.8055** | **4.6527** | **6.1614** |

The random forest is the production model. Its in-sample R² is 97.40 against a
held-out 0.8055, so a good part of that training score is memorisation — the
held-out figure is the one to quote.

## Pipeline

1. **Data loading** — `livability/data.py` reads `data/train.csv` and
   `data/test.csv`, selects the 13 features, and repairs the corrupted
   `Property_Type` value `#R%$G&867` back to `Ranch_Home`.

2. **Preprocessing** — `livability/preprocessing.py` imputes missing values
   (mean for continuous columns, most frequent for count and categorical
   columns) and label-encodes the six categorical features. The preprocessor is
   fitted on the training split and reused for the test split so both share one
   encoding.

3. **Modelling** — `livability/models.py` provides the two regressors from the
   paper: `LinearRegression` and `RandomForestRegressor(n_estimators=250)`.

4. **Training and evaluation** — `livability/train.py` holds out 20% of the
   training data to score both models (R², MAE, RMSE), then refits the random
   forest on the full training set, saves it to `model_1.pkl`, and writes test
   predictions to `get_a_room_rfr_250.csv`.

5. **Inference** — `app.py` loads `model_1.pkl` and predicts a score from the 13
   values entered in the Streamlit form.

## Workflow Flowchart

```mermaid
flowchart TD
    A[train.csv / test.csv] --> B[livability/data.py]
    B --> C[Repair corrupted Property_Type]
    C --> D[livability/preprocessing.py]
    D --> E[Impute missing values]
    E --> F[Label-encode categoricals]
    F --> G[livability/train.py]
    G --> H[Hold out 20% and score both models]
    G --> I[Fit RandomForestRegressor n=250]
    I --> J[Save model_1.pkl and encoders.pkl]
    I --> K[Write get_a_room_rfr_250.csv]
    J --> L[app.py Streamlit form]
    L --> M[Predict livability score]
```

## Methodology

Linear regression provides an interpretable baseline: it fits a straight line
through the feature space by least squares, giving a direct read on which
features push the score up or down.

Random forest regression is the production model. It builds many decision trees
on bootstrapped samples and averages their predictions, which corrects the
tendency of a single decision tree to overfit its training set and handles the
non-linear interactions between features such as air quality, crime rate and
traffic density.

## Visualisations

`livability/visualize.py` reproduces the exploratory plots from the paper:
property type counts, mean livability score by property type, mean area by
property type, and a per-property-type scatter of score against area.

## Repository Structure

```text
.
├── README.md
├── app.py                       # Streamlit front-end
├── requirements.txt
├── data/                        # train.csv and test.csv go here
├── livability/
│   ├── config.py                # Feature lists, paths and model parameters
│   ├── data.py                  # CSV loading and Property_Type repair
│   ├── preprocessing.py         # Imputation and label encoding
│   ├── models.py                # LinearRegression and RandomForestRegressor
│   ├── evaluate.py              # R2, MAE and RMSE
│   ├── train.py                 # Training entry point
│   ├── inference.py             # Loads the saved model for prediction
│   └── visualize.py             # Exploratory plots
└── notebooks/
    └── Mini_Project_Final_py.ipynb   # Original Colab notebook, kept for reference
```

## Encoding reference

`LabelEncoder` assigns codes alphabetically, starting at 0. The actual mapping
learned from `data/train.csv` is:

| Feature | Codes |
|---------|-------|
| `Property_Type` | 0 Apartment · 1 Bungalow · 2 Container Home · 3 Duplex · 4 Ranch_Home · 5 Single-family home |
| `Furnishing` | 0 Fully Furnished · 1 Semi_Furnished · 2 Unfurnished |
| `Power_Backup` | 0 NOT MENTIONED · 1 No · 2 Yes |
| `Water_Supply` | 0 All time · 1 NOT MENTIONED · 2 Once in a day - Evening · 3 Once in a day - Morning · 4 Once in two days |
| `Crime_Rate` | 0 Slightly above average · 1 Slightly below average · 2 Well above average · 3 Well below average |
| `Dust_and_Noise` | 0 High · 1 Low · 2 Medium |

Training saves these to `encoders.pkl`; recover them at any time with
`FeaturePreprocessor.encoding_legend()`.

## Notes

- **Three of the six legends in the Streamlit form are wrong.** Checked against
  the real training data:
  - `Property_Type` — the form is 1-based (`1-Apartment`) but the encoder is
    0-based, and the form omits `Ranch_Home`.
  - `Furnishing` — the form lists only `1-Furnished` and `2-Unfurnished`, but
    there are three classes and code 1 is `Semi_Furnished`.
  - `Dust_and_Noise` — the form says `1-Medium, 2-Low`; alphabetical ordering
    makes it `1-Low, 2-Medium`.

  `Power_Backup`, `Water_Supply` and `Crime_Rate` are correct, though the
  `Crime_Rate` form omits code 0 (`Slightly above average`).
- The original notebook fitted separate `LabelEncoder`s on the train and test
  sets, which can assign different codes to the same category in each split. The
  refactored pipeline fits once on training data and reuses it.
- **`train.csv` has no missing values at all.** The imputation step only does
  real work on `test.csv`, which has 228 missing `Furnishing` values. Fitting the
  imputers on training data and applying them to test is what fills those.
