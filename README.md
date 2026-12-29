# Telco Customer Churn Prediction App

An end-to-end **Streamlit** web application for predicting telecom customer churn using a trained `scikit-learn` `Pipeline` (`ColumnTransformer` + tuned `XGBClassifier`) and **SHAP** (`TreeExplainer`) explainability.

## Features

- **Batch Prediction (`📊 Batch Prediction`)**
  - Upload `.csv` or `.xlsx` files, or load the bundled IBM Telco sample dataset (`telco.csv`, 7,043 rows).
  - Validates all 33 required model input columns, reports any missing columns clearly, preserves `Customer ID` for display, and ignores extra columns during scoring.
  - Cleans data identically to training (`Total Charges` blanks -> `0`, missing categoricals -> `"None"`, whitespace trimmed).
  - Displays KPI cards, risk-level color-coded results table (`Low < 0.35`, `Medium 0.35–0.65`, `High > 0.65`), filters by Risk Level & Contract Type, Plotly visualizations, CSV export, and an expandable global SHAP driver chart (sampled up to 500 rows).
  - Includes a downloadable empty CSV input template with all 33 required headers.
- **Single Customer (`👤 Single Customer`)**
  - Structured 33-field form grouped into *Demographics*, *Services*, and *Contract & Billing*.
  - Interactive churn probability gauge, progress bar, Yes/No decision at the adjustable sidebar threshold (`0.20–0.80`, default `0.55`), plain-English retention recommendations, and top-8 SHAP feature drivers.
- **About (`ℹ️ About`)**
  - Project methodology, held-out test metrics (**ROC-AUC 0.913**, **Churn Recall 0.85**, **Churn Precision 0.61**), key churn drivers, and limitations.

## Project Structure

```text
churn-app/
├── app.py                  # Streamlit UI and navigation
├── utils.py                # Model loading, validation, cleaning, prediction, SHAP helpers
├── churn_model.pkl         # Trained sklearn Pipeline (ColumnTransformer + XGBClassifier)
├── telco.csv               # IBM Telco Customer Churn sample dataset (7,043 rows, 50 cols)
├── requirements.txt        # Pinned package versions matching the model training environment
├── .streamlit/
│   └── config.toml         # Custom Streamlit theme
├── .gitignore
└── README.md
```

## Run Locally (Windows PowerShell)

From the parent project directory (`d:\Desktop\HCL_AI_&_ML`) or inside `churn-app`:

```powershell
cd churn-app
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

> **Note on Python & Model Versions:** `churn_model.pkl` was trained with `scikit-learn==1.6.1` and `xgboost==3.2.0` on NumPy 2.x. Use **Python 3.11 or 3.12** and install from `requirements.txt` so the pickle loads cleanly.

## Deploy to Streamlit Community Cloud

### 1. Push `churn-app` to GitHub

Open a terminal inside `churn-app` and run:

```bash
git init
git add .
git commit -m "Initial commit: Telco Customer Churn Streamlit app"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPO-NAME>.git
git push -u origin main
```

*(Note: `churn_model.pkl` is ~500 KB and `telco.csv` is ~1.9 MB, so both fit cleanly in standard GitHub without Git LFS.)*

### 2. Deploy on share.streamlit.io

1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **Create app** (or **New app**).
3. Select your GitHub repository (`<YOUR-USERNAME>/<YOUR-REPO-NAME>`) and branch (`main`).
4. Set **Main file path** to `app.py`.
5. Open **Advanced settings** and choose **Python 3.11** (or **3.12**).
6. Click **Deploy!** — Streamlit Community Cloud will install `requirements.txt` and launch the app.
