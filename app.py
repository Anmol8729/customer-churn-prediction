"""
Telco Customer Churn Prediction — Streamlit Web Application.

Pages:
1. Batch Prediction: CSV/XLSX upload, validation, scoring, filtering, charts, and SHAP summary.
2. Single Customer: 33-field interactive form, risk gauge, recommendations, and top-8 SHAP factors.
3. About: Project overview, methodology, test metrics, key churn drivers, and limitations.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    CATEGORICAL_OPTIONS,
    DEFAULT_THRESHOLD,
    REQUIRED_COLUMNS,
    YES_NO_OPTIONS,
    assign_risk_level,
    build_batch_results_df,
    build_recommendation,
    clean_features,
    compute_shap_single,
    compute_shap_summary,
    get_template_csv_bytes,
    load_explainer,
    load_model,
    load_sample_data,
    predict_churn,
    read_uploaded_file,
    validate_columns,
)

# Allow Pandas Styler to color-code full 7,043-row tables cleanly
pd.set_option("styler.render.max_elements", 1_000_000)

RISK_COLORS = {
    "Low": "#16A34A",
    "Medium": "#D97706",
    "High": "#DC2626",
}


def inject_custom_css() -> None:
    """Apply clean, mobile-friendly card and badge styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .risk-pill {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.9rem;
        }
        .risk-low { background: #DCFCE7; color: #166534; }
        .risk-medium { background: #FEF3C7; color: #92400E; }
        .risk-high { background: #FEE2E2; color: #991B1B; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_risk_column(val: str) -> str:
    """Color-code Risk Level cells inside the batch results table."""
    styles = {
        "Low": "background-color: #DCFCE7; color: #166534; font-weight: 600;",
        "Medium": "background-color: #FEF3C7; color: #92400E; font-weight: 600;",
        "High": "background-color: #FEE2E2; color: #991B1B; font-weight: 600;",
    }
    return styles.get(val, "")


def render_sidebar() -> tuple[str, float]:
    """Render sidebar navigation, decision threshold slider, and risk legend."""
    with st.sidebar:
        st.title("📡 Churn Predictor")
        st.caption("IBM Telco Customer Churn Analytics")

        page = st.radio(
            "Navigation",
            options=["📊 Batch Prediction", "👤 Single Customer", "ℹ️ About"],
            index=0,
        )

        st.divider()
        threshold = st.slider(
            "Churn Decision Threshold",
            min_value=0.20,
            max_value=0.80,
            value=DEFAULT_THRESHOLD,
            step=0.01,
            help="Customers with predicted probability >= threshold are flagged as 'Yes' (will churn).",
        )
        st.caption(f"Rule: Probability >= **{threshold:.2f}** -> Will Churn = **Yes**")

        st.divider()
        st.markdown("**Risk Level Bands**")
        st.markdown(
            "- 🟢 **Low:** `< 0.35`\n"
            "- 🟡 **Medium:** `0.35 – 0.65`\n"
            "- 🔴 **High:** `> 0.65`"
        )

        st.divider()
        st.caption("Model: Tuned XGBoost Pipeline · Test ROC-AUC: **0.913**")

    return page, threshold


def render_batch_page(model, explainer, threshold: float) -> None:
    """Render the Batch Prediction page."""
    st.header("📊 Batch Customer Churn Prediction")
    st.write(
        "Upload a CSV or Excel file with customer records, or load the bundled IBM Telco "
        "sample dataset to score churn risk and explore churn drivers."
    )

    # Action controls: template download + sample data trigger
    col_upload, col_actions = st.columns([2.2, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload customer file (.csv or .xlsx)",
            accept_multiple_files=False,
            help="Must contain the 33 required model input columns. Extra columns like Customer ID are preserved for display.",
        )

    with col_actions:
        st.write("")
        if st.button("Load Sample Data (telco.csv)", type="primary", width="stretch"):
            st.session_state["use_sample_data"] = True
            if uploaded_file is not None:
                st.session_state["last_upload_token"] = f"{uploaded_file.name}:{uploaded_file.size}"

        st.download_button(
            label="Download Input Template (CSV)",
            data=get_template_csv_bytes(),
            file_name="telco_churn_input_template.csv",
            mime="text/csv",
            width="stretch",
        )

    # Determine active data source (newly uploaded file overrides sample button)
    if uploaded_file is not None:
        token = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("last_upload_token") != token:
            st.session_state["use_sample_data"] = False
            st.session_state["last_upload_token"] = token

    raw_df: pd.DataFrame | None = None
    source_label = ""

    if st.session_state.get("use_sample_data"):
        try:
            raw_df = load_sample_data()
            source_label = "Sample dataset (`telco.csv`)"
        except Exception as exc:
            st.error(f"Could not load sample dataset: {exc}")
            return
    elif uploaded_file is not None:
        raw_df, err = read_uploaded_file(uploaded_file)
        if err:
            st.error(err)
            return
        source_label = f"Uploaded file (`{uploaded_file.name}`)"
    else:
        st.info(
            "Upload a `.csv` / `.xlsx` file above or click **Load Sample Data (telco.csv)** to begin."
        )
        return

    # Validate required 33 columns
    missing_cols, extra_cols = validate_columns(raw_df)
    if missing_cols:
        st.error(
            f"Missing **{len(missing_cols)}** required column(s): "
            + ", ".join(f"`{col}`" for col in missing_cols)
        )
        st.caption(
            "Tip: Use **Download Input Template (CSV)** to get the exact 33 column headers."
        )
        return

    st.success(f"Loaded **{len(raw_df):,}** customer rows from {source_label}.")
    if extra_cols:
        preview = ", ".join(extra_cols[:6])
        more = f" (+{len(extra_cols) - 6} more)" if len(extra_cols) > 6 else ""
        id_note = "`Customer ID` kept for display; other " if "Customer ID" in extra_cols else ""
        st.caption(f"Extra columns detected ({preview}{more}) — {id_note}extra columns ignored during scoring.")

    # Clean data and score
    clean_df, clean_warnings = clean_features(raw_df)
    if clean_warnings:
        st.warning("Some values were normalized during cleaning.")
        with st.expander("View cleaning details"):
            for msg in clean_warnings:
                st.write(f"- {msg}")

    probabilities, predictions, risk_levels = predict_churn(model, clean_df, threshold)
    results_df = build_batch_results_df(raw_df, clean_df, probabilities, predictions, risk_levels)

    # KPI Cards
    total_customers = len(results_df)
    predicted_churners = int((results_df["Will Churn"] == "Yes").sum())
    churn_rate = (predicted_churners / total_customers * 100.0) if total_customers else 0.0
    avg_prob = float(results_df["Churn Probability"].mean() * 100.0) if total_customers else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", f"{total_customers:,}")
    k2.metric("Predicted Churners", f"{predicted_churners:,}")
    k3.metric("Predicted Churn Rate", f"{churn_rate:.1f}%")
    k4.metric("Avg. Churn Probability", f"{avg_prob:.1f}%")

    st.divider()

    # Filters
    st.subheader("Prediction Results")
    f1, f2 = st.columns(2)
    with f1:
        selected_risks = st.multiselect(
            "Filter by Risk Level",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
    with f2:
        contract_options = sorted(results_df["Contract"].unique().tolist())
        selected_contracts = st.multiselect(
            "Filter by Contract Type",
            options=contract_options,
            default=contract_options,
        )

    filtered_df = results_df[
        results_df["Risk Level"].isin(selected_risks)
        & results_df["Contract"].isin(selected_contracts)
    ].copy()

    # Display table (concise columns with color-coded Risk Level)
    display_cols = [
        *(["Customer ID"] if "Customer ID" in filtered_df.columns else []),
        "Contract",
        "Tenure in Months",
        "Monthly Charge",
        "Churn Probability",
        "Will Churn",
        "Risk Level",
    ]
    table_df = filtered_df[display_cols].sort_values("Churn Probability", ascending=False)

    if table_df.empty:
        st.warning("No customers match the selected filters.")
    else:
        styled_table = (
            table_df.style.map(style_risk_column, subset=["Risk Level"])
            .format(
                {
                    "Churn Probability": "{:.1%}",
                    "Monthly Charge": "${:,.2f}",
                }
            )
        )
        st.dataframe(styled_table, width="stretch", hide_index=True, height=380)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download Results as CSV ({len(filtered_df):,} rows)",
        data=csv_bytes,
        file_name="churn_predictions.csv",
        mime="text/csv",
    )

    st.divider()

    # Visualizations
    st.subheader("Churn Analytics")
    c1, c2 = st.columns(2)

    with c1:
        risk_counts = (
            results_df["Risk Level"]
            .value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
            .reset_index()
        )
        risk_counts.columns = ["Risk Level", "Customers"]
        fig_risk = px.bar(
            risk_counts,
            x="Risk Level",
            y="Customers",
            color="Risk Level",
            color_discrete_map=RISK_COLORS,
            text="Customers",
            title="Risk Level Distribution",
        )
        fig_risk.update_layout(showlegend=False, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_risk, width="stretch")

    with c2:
        fig_hist = px.histogram(
            results_df,
            x="Churn Probability",
            nbins=25,
            title="Churn Probability Distribution",
            color_discrete_sequence=["#2563EB"],
        )
        fig_hist.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Threshold ({threshold:.2f})",
            annotation_position="top right",
        )
        fig_hist.update_layout(
            xaxis_title="Predicted Churn Probability",
            yaxis_title="Customers",
            margin=dict(t=45, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_hist, width="stretch")

    # Churn rate by Contract
    contract_summary = (
        results_df.groupby("Contract", as_index=False)
        .agg(
            Customers=("Will Churn", "size"),
            Churners=("Will Churn", lambda s: int((s == "Yes").sum())),
        )
    )
    contract_summary["Predicted Churn Rate (%)"] = (
        contract_summary["Churners"] / contract_summary["Customers"] * 100.0
    ).round(1)

    fig_contract = px.bar(
        contract_summary.sort_values("Predicted Churn Rate (%)", ascending=False),
        x="Contract",
        y="Predicted Churn Rate (%)",
        text="Predicted Churn Rate (%)",
        color="Predicted Churn Rate (%)",
        color_continuous_scale="Reds",
        title="Predicted Churn Rate by Contract Type",
        hover_data=["Customers", "Churners"],
    )
    fig_contract.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_contract.update_layout(coloraxis_showscale=False, margin=dict(t=45, b=20, l=20, r=20))
    st.plotly_chart(fig_contract, width="stretch")

    # Optional global SHAP summary expander
    with st.expander("🔍 What drives churn overall (SHAP summary on up to 500 rows)"):
        st.caption(
            "Mean absolute SHAP value across a random sample of up to 500 customers — "
            "shows which features have the strongest overall influence on predicted churn."
        )
        shap_summary_df = compute_shap_summary(model, explainer, clean_df, max_rows=500, top_n=15)
        fig_shap_global = px.bar(
            shap_summary_df.sort_values("mean_abs_shap", ascending=True),
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale="Blues",
            labels={"mean_abs_shap": "Mean |SHAP value| (impact on log-odds)", "feature": "Feature"},
            title="Top 15 Global Churn Drivers",
        )
        fig_shap_global.update_layout(
            coloraxis_showscale=False,
            height=480,
            margin=dict(t=45, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_shap_global, width="stretch")


def render_single_page(model, explainer, threshold: float) -> None:
    """Render the Single Customer Prediction & SHAP Explainability page."""
    st.header("👤 Single Customer Churn Prediction")
    st.write(
        "Enter all 33 customer attributes below to estimate churn probability, "
        "inspect top SHAP drivers, and view tailored retention recommendations."
    )

    with st.form("single_customer_form"):
        # --- Section 1: Demographics ---
        st.subheader("1. Demographics")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            gender = st.selectbox("Gender", CATEGORICAL_OPTIONS["Gender"], index=1)
            age = st.number_input("Age", min_value=18, max_value=100, value=42, step=1)
            under_30 = st.selectbox("Under 30", YES_NO_OPTIONS, index=0)
        with d2:
            senior = st.selectbox("Senior Citizen", YES_NO_OPTIONS, index=0)
            married = st.selectbox("Married", YES_NO_OPTIONS, index=0)
            dependents = st.selectbox("Dependents", YES_NO_OPTIONS, index=0)
        with d3:
            num_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=0, step=1)
            population = st.number_input("Population", min_value=0, max_value=500000, value=25000, step=500)
        with d4:
            referred = st.selectbox("Referred a Friend", YES_NO_OPTIONS, index=0)
            num_referrals = st.number_input("Number of Referrals", min_value=0, max_value=20, value=0, step=1)

        st.divider()

        # --- Section 2: Services ---
        st.subheader("2. Services")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            phone_service = st.selectbox("Phone Service", YES_NO_OPTIONS, index=1)
            multiple_lines = st.selectbox("Multiple Lines", YES_NO_OPTIONS, index=1)
            avg_ld = st.number_input(
                "Avg Monthly Long Distance Charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=22.5,
                step=0.5,
            )
            internet_service = st.selectbox("Internet Service", YES_NO_OPTIONS, index=1)
        with s2:
            internet_type = st.selectbox("Internet Type", CATEGORICAL_OPTIONS["Internet Type"], index=3)
            avg_gb = st.number_input("Avg Monthly GB Download", min_value=0, max_value=500, value=25, step=1)
            unlimited_data = st.selectbox("Unlimited Data", YES_NO_OPTIONS, index=1)
            online_security = st.selectbox("Online Security", YES_NO_OPTIONS, index=0)
        with s3:
            online_backup = st.selectbox("Online Backup", YES_NO_OPTIONS, index=0)
            device_protection = st.selectbox("Device Protection Plan", YES_NO_OPTIONS, index=0)
            premium_support = st.selectbox("Premium Tech Support", YES_NO_OPTIONS, index=0)
        with s4:
            streaming_tv = st.selectbox("Streaming TV", YES_NO_OPTIONS, index=1)
            streaming_movies = st.selectbox("Streaming Movies", YES_NO_OPTIONS, index=1)
            streaming_music = st.selectbox("Streaming Music", YES_NO_OPTIONS, index=0)

        st.divider()

        # --- Section 3: Contract & Billing ---
        st.subheader("3. Contract & Billing")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            tenure = st.slider("Tenure in Months", min_value=0, max_value=72, value=6, step=1)
            contract = st.selectbox("Contract", CATEGORICAL_OPTIONS["Contract"], index=0)
            offer = st.selectbox("Offer", CATEGORICAL_OPTIONS["Offer"], index=5)
        with b2:
            paperless = st.selectbox("Paperless Billing", YES_NO_OPTIONS, index=1)
            payment_method = st.selectbox("Payment Method", CATEGORICAL_OPTIONS["Payment Method"], index=0)
        with b3:
            monthly_charge = st.number_input("Monthly Charge ($)", min_value=0.0, max_value=300.0, value=89.5, step=0.5)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=540.0, step=10.0)
        with b4:
            total_refunds = st.number_input("Total Refunds ($)", min_value=0.0, max_value=500.0, value=0.0, step=1.0)
            total_extra_data = st.number_input("Total Extra Data Charges ($)", min_value=0, max_value=1000, value=0, step=5)

        submitted = st.form_submit_button("Predict Customer Churn", type="primary", width="stretch")

    if not submitted:
        return

    customer_input = {
        "Gender": gender,
        "Age": age,
        "Under 30": under_30,
        "Senior Citizen": senior,
        "Married": married,
        "Dependents": dependents,
        "Number of Dependents": num_dependents,
        "Population": population,
        "Referred a Friend": referred,
        "Number of Referrals": num_referrals,
        "Tenure in Months": tenure,
        "Offer": offer,
        "Phone Service": phone_service,
        "Avg Monthly Long Distance Charges": avg_ld,
        "Multiple Lines": multiple_lines,
        "Internet Service": internet_service,
        "Internet Type": internet_type,
        "Avg Monthly GB Download": avg_gb,
        "Online Security": online_security,
        "Online Backup": online_backup,
        "Device Protection Plan": device_protection,
        "Premium Tech Support": premium_support,
        "Streaming TV": streaming_tv,
        "Streaming Movies": streaming_movies,
        "Streaming Music": streaming_music,
        "Unlimited Data": unlimited_data,
        "Contract": contract,
        "Paperless Billing": paperless,
        "Payment Method": payment_method,
        "Monthly Charge": monthly_charge,
        "Total Charges": total_charges,
        "Total Refunds": total_refunds,
        "Total Extra Data Charges": total_extra_data,
    }

    input_df = pd.DataFrame([customer_input])[REQUIRED_COLUMNS]
    clean_row_df, _ = clean_features(input_df)
    probs, preds, risks = predict_churn(model, clean_row_df, threshold)

    prob = float(probs[0])
    pred_label = str(preds[0])
    risk_level = risks[0]

    st.divider()
    st.subheader("Prediction Result")

    col_gauge, col_summary = st.columns([1.2, 1.3])

    with col_gauge:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100.0,
                number={"suffix": "%", "valueformat": ".1f"},
                title={"text": "Churn Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": RISK_COLORS[risk_level]},
                    "steps": [
                        {"range": [0, 35], "color": "#DCFCE7"},
                        {"range": [35, 65], "color": "#FEF3C7"},
                        {"range": [65, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {
                        "line": {"color": "#0F172A", "width": 3},
                        "thickness": 0.8,
                        "value": threshold * 100.0,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=280, margin=dict(t=45, b=10, l=20, r=20))
        st.plotly_chart(fig_gauge, width="stretch")
        st.progress(min(max(prob, 0.0), 1.0))

    with col_summary:
        m1, m2 = st.columns(2)
        m1.metric(
            "Will Churn?",
            pred_label,
            delta=f"Threshold {threshold:.2f}",
            delta_color="off",
        )
        m2.metric("Risk Level", risk_level)

        pill_class = f"risk-{risk_level.lower()}"
        st.markdown(
            f'<span class="risk-pill {pill_class}">{risk_level} Risk ({prob:.1%})</span>',
            unsafe_allow_html=True,
        )

        st.markdown("#### Recommended Retention Actions")
        for rec in build_recommendation(customer_input, prob, threshold):
            st.write(f"- {rec}")

    st.divider()
    st.subheader("Top 8 SHAP Churn Factors (Explainability)")
    st.caption(
        "Red bars push the prediction **toward churn** (positive SHAP value); "
        "blue bars push **away from churn** (negative SHAP value)."
    )

    shap_df = compute_shap_single(model, explainer, clean_row_df, top_n=8)
    shap_plot_df = shap_df.sort_values("abs_shap", ascending=True)

    fig_shap = px.bar(
        shap_plot_df,
        x="shap_value",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map={
            "Pushes toward churn": "#DC2626",
            "Pushes away from churn": "#2563EB",
        },
        labels={"shap_value": "SHAP Value (impact on churn log-odds)", "feature": "Feature"},
        title="Top 8 Factors Driving This Customer's Prediction",
    )
    fig_shap.add_vline(x=0, line_color="#475569", line_width=1)
    fig_shap.update_layout(
        height=380,
        legend_title_text="Impact Direction",
        margin=dict(t=45, b=20, l=20, r=20),
    )
    st.plotly_chart(fig_shap, width="stretch")


def render_about_page() -> None:
    """Render the About page with methodology, metrics, findings, and limitations."""
    st.header("ℹ️ About This Project")
    st.write(
        "This application predicts telecom customer churn probability using a trained "
        "scikit-learn `Pipeline` (`ColumnTransformer` preprocessing + tuned `XGBClassifier`) "
        "and explains predictions using **SHAP** (`TreeExplainer`)."
    )

    st.subheader("Held-Out Test Performance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test ROC-AUC", "0.913")
    m2.metric("Churn Recall", "0.85")
    m3.metric("Churn Precision", "0.61")
    m4.metric("Default Threshold", f"{DEFAULT_THRESHOLD:.2f}")

    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Data & Feature Engineering")
        st.markdown(
            """
            - **Dataset:** IBM Telco Customer Churn (`telco.csv`, 7,043 customer records).
            - **Leakage Prevention:** Post-churn and target-proxy columns (`Churn Label`, `Churn Score`, `Churn Category`, `Churn Reason`, `Customer Status`, `Satisfaction Score`, `CLTV`, `Total Revenue`, `Total Long Distance Charges`) and geographic identifiers were excluded before training.
            - **33 Input Features:** Demographics (age, dependents, referrals), subscribed phone/internet/streaming services, and contract/billing details.
            - **Preprocessing:** `StandardScaler` for 11 numeric features and `OneHotEncoder(handle_unknown="ignore")` for 22 categorical features.
            """
        )

        st.subheader("Modeling Method")
        st.markdown(
            """
            - Evaluated **Logistic Regression**, **Random Forest**, and **XGBoost** using **5-fold cross-validation**.
            - Selected and hyperparameter-tuned **XGBoost** (`XGBClassifier`), capturing non-linear interactions across contract, tenure, and service bundles.
            - Integrated **SHAP TreeExplainer** on the transformed feature matrix for both per-customer and global explanations.
            """
        )

    with col_right:
        st.subheader("Key Churn Drivers Found")
        st.markdown(
            """
            - **Month-to-Month Contracts:** Flexibility without commitment strongly increases churn risk compared to 1-Year or 2-Year contracts.
            - **Short Tenure:** Customers in their first few months have markedly higher attrition.
            - **Few Referrals & Few Dependents:** Single-user households with zero referrals show weaker retention.
            - **High Monthly Charges:** Steep recurring bills (especially without security/support add-ons) elevate churn likelihood.
            - **Offer E:** Customers associated with Offer E exhibit higher churn propensity relative to other promotional offers.
            """
        )

        st.subheader("Limitations")
        st.markdown(
            """
            - Trained on **synthetic IBM Telco benchmark data**; real-world telecom populations and pricing may differ.
            - Outputs are **probabilities, not certainties** — use the sidebar threshold slider (`0.20–0.80`) to balance retention outreach cost (precision) against catching at-risk customers (recall).
            - Correlation/SHAP attributions describe model behavior and do not by themselves prove causal effects of retention offers.
            """
        )


def main() -> None:
    st.set_page_config(
        page_title="Telco Customer Churn Predictor",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    try:
        model = load_model()
        explainer = load_explainer(model)
    except Exception as exc:
        st.error(f"Startup Error: {exc}")
        st.stop()

    page, threshold = render_sidebar()

    if page == "📊 Batch Prediction":
        render_batch_page(model, explainer, threshold)
    elif page == "👤 Single Customer":
        render_single_page(model, explainer, threshold)
    else:
        render_about_page()


if __name__ == "__main__":
    main()
