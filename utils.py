"""
Utility helpers for the Telco Customer Churn Prediction Streamlit app.

Handles model loading, file parsing, schema validation, data cleaning,
batch/single inference, SHAP explainability, and retention recommendations.
All file paths are resolved relative to this module using pathlib.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

# Base directory of the app (relative path resolution for portability & Cloud deploy)
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "churn_model.pkl"
SAMPLE_DATA_PATH = APP_DIR / "telco.csv"

DEFAULT_THRESHOLD = 0.55

# Exact 33 input columns expected by the trained scikit-learn Pipeline
REQUIRED_COLUMNS: list[str] = [
    "Gender",
    "Age",
    "Under 30",
    "Senior Citizen",
    "Married",
    "Dependents",
    "Number of Dependents",
    "Population",
    "Referred a Friend",
    "Number of Referrals",
    "Tenure in Months",
    "Offer",
    "Phone Service",
    "Avg Monthly Long Distance Charges",
    "Multiple Lines",
    "Internet Service",
    "Internet Type",
    "Avg Monthly GB Download",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Extra Data Charges",
]

NUMERIC_COLUMNS: list[str] = [
    "Age",
    "Number of Dependents",
    "Population",
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly Long Distance Charges",
    "Avg Monthly GB Download",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Extra Data Charges",
]

YES_NO_OPTIONS: list[str] = ["No", "Yes"]

# Verified category options from telco.csv and the pipeline's OneHotEncoder
CATEGORICAL_OPTIONS: dict[str, list[str]] = {
    "Gender": ["Female", "Male"],
    "Under 30": YES_NO_OPTIONS,
    "Senior Citizen": YES_NO_OPTIONS,
    "Married": YES_NO_OPTIONS,
    "Dependents": YES_NO_OPTIONS,
    "Referred a Friend": YES_NO_OPTIONS,
    "Offer": ["None", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"],
    "Phone Service": YES_NO_OPTIONS,
    "Multiple Lines": YES_NO_OPTIONS,
    "Internet Service": YES_NO_OPTIONS,
    "Internet Type": ["None", "DSL", "Cable", "Fiber Optic"],
    "Online Security": YES_NO_OPTIONS,
    "Online Backup": YES_NO_OPTIONS,
    "Device Protection Plan": YES_NO_OPTIONS,
    "Premium Tech Support": YES_NO_OPTIONS,
    "Streaming TV": YES_NO_OPTIONS,
    "Streaming Movies": YES_NO_OPTIONS,
    "Streaming Music": YES_NO_OPTIONS,
    "Unlimited Data": YES_NO_OPTIONS,
    "Contract": ["Month-to-Month", "One Year", "Two Year"],
    "Paperless Billing": YES_NO_OPTIONS,
    "Payment Method": ["Bank Withdrawal", "Credit Card", "Mailed Check"],
}

CATEGORICAL_COLUMNS: list[str] = list(CATEGORICAL_OPTIONS.keys())


@st.cache_resource(show_spinner="Loading churn prediction model...")
def load_model() -> Any:
    """Load the trained scikit-learn Pipeline from churn_model.pkl."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH.name}'. "
            "Ensure churn_model.pkl is in the same folder as app.py."
        )

    try:
        # XGBoost emits a generic UserWarning when unpickling a Booster object;
        # keep real version mismatch warnings visible while loading cleanly.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*loading a serialized model.*",
                category=UserWarning,
            )
            return joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            "Failed to load churn_model.pkl. This usually happens if the installed "
            "scikit-learn or xgboost versions do not match the training environment "
            "(expected scikit-learn==1.6.1, xgboost==3.2.0). "
            f"Original error: {exc}"
        ) from exc


@st.cache_resource(show_spinner=False)
def load_explainer(_model: Any) -> shap.TreeExplainer:
    """Create and cache a SHAP TreeExplainer for the XGBoost classifier step."""
    steps = list(_model.named_steps.keys())
    classifier = _model.named_steps[steps[-1]]
    return shap.TreeExplainer(classifier)


@st.cache_data(show_spinner="Loading sample telco dataset...")
def load_sample_data() -> pd.DataFrame:
    """Load the bundled 50-column IBM Telco sample dataset."""
    if not SAMPLE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Sample dataset '{SAMPLE_DATA_PATH.name}' not found next to app.py."
        )
    return pd.read_csv(SAMPLE_DATA_PATH)


def read_uploaded_file(uploaded_file: Any) -> tuple[pd.DataFrame | None, str | None]:
    """
    Safely parse an uploaded CSV or Excel (.xlsx) file into a DataFrame.

    Returns:
        (dataframe, error_message) where one of the two is None.
    """
    if uploaded_file is None:
        return None, "No file was uploaded."

    filename = getattr(uploaded_file, "name", "")
    ext = Path(filename).suffix.lower()

    if ext not in {".csv", ".xlsx"}:
        return (
            None,
            f"Unsupported file type '{ext or 'unknown'}'. Please upload a `.csv` or `.xlsx` file.",
        )

    if getattr(uploaded_file, "size", None) == 0:
        return None, f"The uploaded file '{filename}' is empty (0 bytes)."

    try:
        uploaded_file.seek(0)
        if ext == ".csv":
            try:
                df = pd.read_csv(uploaded_file)
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding="latin1")
        else:
            df = pd.read_excel(uploaded_file, engine="openpyxl")
    except pd.errors.EmptyDataError:
        return None, f"The CSV file '{filename}' contains no data or headers."
    except Exception as exc:
        return None, f"Could not read '{filename}': {exc}"

    if df.empty:
        return None, f"The file '{filename}' has headers but 0 customer rows."

    # Normalize accidental whitespace around column headers
    df.columns = [str(col).strip() for col in df.columns]
    return df, None


def validate_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Verify that all 33 required model input columns exist in df.

    Returns:
        (missing_columns, extra_columns)
    """
    present = set(df.columns)
    missing = [col for col in REQUIRED_COLUMNS if col not in present]
    extra = [col for col in df.columns if col not in REQUIRED_COLUMNS]
    return missing, extra


def clean_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Apply the exact training-time cleaning steps on the 33 input columns.

    - Converts Total Charges (and other numeric columns) to numeric; blanks -> 0.
    - Fills missing categorical values (e.g., Offer, Internet Type) with "None".
    - Trims whitespace on string/categorical columns.
    - Collects non-fatal warnings for unexpected values so the UI stays safe.
    """
    cleaned = df[REQUIRED_COLUMNS].copy()
    cleaning_warnings: list[str] = []

    # Clean numeric columns (Total Charges blanks -> 0 as in training)
    for col in NUMERIC_COLUMNS:
        series = cleaned[col]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            stripped = series.astype(str).str.strip()
            is_blank = series.isna() | stripped.isin(["", "nan", "NaN", "None", "null", "NULL"])
            coerced = pd.to_numeric(stripped.where(~is_blank, np.nan), errors="coerce")
        else:
            is_blank = series.isna()
            coerced = pd.to_numeric(series, errors="coerce")

        bad_non_blank = int((coerced.isna() & ~is_blank).sum())
        blank_count = int(is_blank.sum())

        if col == "Total Charges":
            if bad_non_blank > 0:
                cleaning_warnings.append(
                    f"'{col}' had {bad_non_blank} non-numeric value(s) replaced with 0.0."
                )
        else:
            total_filled = bad_non_blank + blank_count
            if total_filled > 0:
                cleaning_warnings.append(
                    f"'{col}' had {total_filled} missing or non-numeric value(s) filled with 0.0."
                )

        cleaned[col] = coerced.fillna(0.0)

    # Clean categorical columns: fill missing with "None" and trim whitespace
    for col in CATEGORICAL_COLUMNS:
        s = cleaned[col].fillna("None").astype(str).str.strip()
        s = s.replace({"": "None", "nan": "None", "NaN": "None", "NULL": "None", "null": "None"})
        cleaned[col] = s

        allowed = set(CATEGORICAL_OPTIONS[col])
        unexpected = sorted(set(s.unique()) - allowed)
        if unexpected:
            preview = ", ".join(unexpected[:5])
            suffix = "..." if len(unexpected) > 5 else ""
            cleaning_warnings.append(
                f"'{col}' contains unexpected value(s) ({preview}{suffix}); "
                "the encoder will treat them as unknown."
            )

    return cleaned, cleaning_warnings


def assign_risk_level(probability: float) -> str:
    """Map a churn probability to Low (<0.35), Medium (0.35-0.65), or High (>0.65)."""
    if probability < 0.35:
        return "Low"
    if probability <= 0.65:
        return "Medium"
    return "High"


def predict_churn(
    model: Any,
    clean_df: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Generate churn probabilities, Yes/No predictions at threshold, and risk bands.
    """
    probabilities = model.predict_proba(clean_df[REQUIRED_COLUMNS])[:, 1]
    predictions = np.where(probabilities >= threshold, "Yes", "No")
    risk_levels = [assign_risk_level(float(p)) for p in probabilities]
    return probabilities, predictions, risk_levels


def build_batch_results_df(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    probabilities: np.ndarray,
    predictions: np.ndarray,
    risk_levels: list[str],
) -> pd.DataFrame:
    """Assemble the display and export DataFrame, keeping Customer ID if present."""
    result = pd.DataFrame(index=raw_df.index)
    if "Customer ID" in raw_df.columns:
        result["Customer ID"] = raw_df["Customer ID"].astype(str).str.strip()

    result["Churn Probability"] = np.round(probabilities, 4)
    result["Will Churn"] = predictions
    result["Risk Level"] = risk_levels

    # Include all 33 cleaned feature columns after the summary columns for filtering & export
    for col in REQUIRED_COLUMNS:
        result[col] = clean_df[col].values

    return result


def get_template_csv_bytes() -> bytes:
    """Return an empty CSV template containing the exact 33 required headers."""
    template_df = pd.DataFrame(columns=REQUIRED_COLUMNS)
    return template_df.to_csv(index=False).encode("utf-8")


def _get_preprocessor(model: Any) -> Any:
    """Return the ColumnTransformer preprocessing step from the pipeline."""
    steps = list(model.named_steps.keys())
    return model.named_steps[steps[0]]


def _extract_positive_shap_values(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across versions into a 2D array (n_rows, n_features)."""
    if isinstance(raw_shap, list):
        # Binary classification list [class_0, class_1]
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0])
    else:
        arr = np.asarray(raw_shap)

    if arr.ndim == 3:
        # Shape (n_rows, n_features, 2)
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def format_transformed_feature_name(
    raw_name: str,
    customer_row: pd.Series | None = None,
) -> str:
    """Turn ColumnTransformer feature names like 'cat__Contract_Month-to-Month' into readable labels."""
    if raw_name.startswith("num__"):
        col = raw_name[5:]
        if customer_row is not None and col in customer_row:
            val = customer_row[col]
            if isinstance(val, (int, float, np.number)):
                formatted_val = f"{val:,.2f}".rstrip("0").rstrip(".") if isinstance(val, float) else f"{val:,}"
                return f"{col} ({formatted_val})"
        return col

    if raw_name.startswith("cat__"):
        remainder = raw_name[5:]
        if "_" in remainder:
            col, cat_val = remainder.rsplit("_", 1)
            return f"{col}: {cat_val}"
        return remainder

    return raw_name


def compute_shap_single(
    model: Any,
    explainer: shap.TreeExplainer,
    clean_row_df: pd.DataFrame,
    top_n: int = 8,
) -> pd.DataFrame:
    """
    Compute top-N SHAP feature contributions for a single customer row.
    """
    pre = _get_preprocessor(model)
    X_trans = pre.transform(clean_row_df[REQUIRED_COLUMNS])
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    feature_names = pre.get_feature_names_out()
    shap_matrix = _extract_positive_shap_values(explainer.shap_values(X_trans))
    row_shap = shap_matrix[0]
    row_series = clean_row_df.iloc[0]

    df_shap = pd.DataFrame(
        {
            "raw_feature": feature_names,
            "feature": [format_transformed_feature_name(f, row_series) for f in feature_names],
            "shap_value": row_shap,
            "abs_shap": np.abs(row_shap),
        }
    )
    df_shap["direction"] = np.where(
        df_shap["shap_value"] >= 0,
        "Pushes toward churn",
        "Pushes away from churn",
    )
    return df_shap.sort_values("abs_shap", ascending=False).head(top_n).reset_index(drop=True)


@st.cache_data(show_spinner="Computing global SHAP feature importance...")
def compute_shap_summary(
    _model: Any,
    _explainer: shap.TreeExplainer,
    clean_df: pd.DataFrame,
    max_rows: int = 500,
    top_n: int = 15,
) -> pd.DataFrame:
    """
    Compute mean |SHAP value| across up to `max_rows` sampled rows for batch explainability.
    """
    sample_df = (
        clean_df[REQUIRED_COLUMNS].sample(n=max_rows, random_state=42)
        if len(clean_df) > max_rows
        else clean_df[REQUIRED_COLUMNS]
    )

    pre = _get_preprocessor(_model)
    X_trans = pre.transform(sample_df)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()

    feature_names = pre.get_feature_names_out()
    shap_matrix = _extract_positive_shap_values(_explainer.shap_values(X_trans))
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)

    df_summary = pd.DataFrame(
        {
            "feature": [format_transformed_feature_name(f) for f in feature_names],
            "mean_abs_shap": mean_abs,
        }
    )
    return df_summary.sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)


def build_recommendation(inputs: dict[str, Any], probability: float, threshold: float) -> list[str]:
    """
    Generate plain-English, actionable retention recommendations tailored to the customer.
    """
    recs: list[str] = []
    contract = str(inputs.get("Contract", ""))
    monthly_charge = float(inputs.get("Monthly Charge", 0.0))
    tenure = int(inputs.get("Tenure in Months", 0))
    offer = str(inputs.get("Offer", "None"))
    internet_type = str(inputs.get("Internet Type", "None"))
    tech_support = str(inputs.get("Premium Tech Support", "No"))
    online_sec = str(inputs.get("Online Security", "No"))
    referrals = int(inputs.get("Number of Referrals", 0))
    payment = str(inputs.get("Payment Method", ""))
    extra_data = float(inputs.get("Total Extra Data Charges", 0.0))
    unlimited = str(inputs.get("Unlimited Data", "No"))

    if contract == "Month-to-Month" and monthly_charge >= 70:
        recs.append(
            "Month-to-month billing with high monthly charges ($"
            f"{monthly_charge:.2f}) elevates churn risk — propose a discounted 1-Year or 2-Year contract lock-in."
        )
    elif contract == "Month-to-Month":
        recs.append(
            "Customer is on a Month-to-Month plan — offer a loyalty discount or bonus data to upgrade to an annual contract."
        )

    if tenure <= 12:
        recs.append(
            f"Short tenure ({tenure} month(s)) is a high-churn window — schedule a proactive onboarding check-in and early-tenure perk."
        )

    if offer in {"Offer E", "None"} and probability >= threshold:
        recs.append(
            f"Current offer ('{offer}') is associated with higher churn — present a targeted retention upgrade (e.g., Offer B or Offer C bill credit)."
        )

    if internet_type == "Fiber Optic" and (tech_support == "No" or online_sec == "No"):
        recs.append(
            "Fiber Optic customer without full protection/support — bundle Online Security or Premium Tech Support at a promotional rate to increase stickiness."
        )

    if extra_data > 0 and unlimited == "No":
        recs.append(
            "Incurred extra data charges without Unlimited Data — recommend switching to an Unlimited Data tier to prevent bill shock."
        )

    if payment == "Mailed Check":
        recs.append(
            "Using Mailed Check — offer a small monthly auto-pay discount for switching to Credit Card or Bank Withdrawal."
        )

    if referrals == 0 and probability >= 0.35:
        recs.append(
            "No referrals recorded yet — introduce a referral credit incentive to strengthen engagement."
        )

    if not recs:
        if probability < threshold:
            recs.append(
                "Low immediate churn signals — maintain service quality and include in standard annual loyalty rewards."
            )
        else:
            recs.append(
                "Schedule a targeted retention outreach call to review plan fit and offer a personalized loyalty credit."
            )

    return recs
