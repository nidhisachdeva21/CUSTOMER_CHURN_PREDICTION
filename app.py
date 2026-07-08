"""
app.py
------
Streamlit frontend for the Customer Churn Prediction project.

Run with:
    streamlit run app.py

This app:
1. Loads the trained pipeline (preprocessing + best model) saved by train_model.py
2. Collects customer details from the user through simple widgets
3. Predicts churn probability and displays the result with a simple gauge
4. Shows model performance info (from model_metadata.json) in the sidebar
"""

import os
import json

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page config (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="centered",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "churn_model.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "models", "model_metadata.json")


# ---------------------------------------------------------------------------
# Cached loaders (so the model isn't reloaded from disk on every interaction)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if not os.path.exists(METADATA_PATH):
        return None
    with open(METADATA_PATH, "r") as f:
        return json.load(f)


model = load_model()
metadata = load_metadata()

# ---------------------------------------------------------------------------
# Guard: model must exist before the app can do anything useful
# ---------------------------------------------------------------------------
if model is None or metadata is None:
    st.error(
        "Trained model not found. Please run `python src/train_model.py` "
        "first to train and save the model, then restart this app."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar: model info
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ Model Information")
    best_name = metadata["best_model_name"]
    best_metrics = metadata["all_model_results"][best_name]

    st.markdown(f"**Best Model:** `{best_name}`")
    st.metric("Test ROC-AUC", f"{best_metrics['test_roc_auc']:.3f}")
    st.metric("Test F1-Score", f"{best_metrics['test_f1']:.3f}")
    st.metric("Test Accuracy", f"{best_metrics['test_accuracy']:.3f}")

    st.divider()
    st.caption("All models tried during GridSearchCV tuning:")
    for name, m in metadata["all_model_results"].items():
        marker = "⭐ " if name == best_name else "• "
        st.caption(f"{marker}{name}: ROC-AUC = {m['test_roc_auc']:.3f}")

    st.divider()
    st.caption(
        f"Trained on {metadata['trained_rows']} rows, "
        f"tested on {metadata['test_rows']} rows."
    )

# ---------------------------------------------------------------------------
# Main title
# ---------------------------------------------------------------------------
st.title("📉 Customer Churn Predictor")
st.write(
    "Fill in the customer's details below and click **Predict** to estimate "
    "the probability that this customer will churn (leave the company)."
)

st.divider()

# ---------------------------------------------------------------------------
# Input form
# ---------------------------------------------------------------------------
with st.form("churn_form"):
    st.subheader("👤 Demographics")
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with col2:
        senior_citizen = st.selectbox("Senior Citizen", ["0", "1"],
                                       format_func=lambda x: "Yes" if x == "1" else "No")
    with col3:
        partner = st.selectbox("Has Partner?", ["Yes", "No"])

    dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

    st.subheader("📞 Services")
    col4, col5 = st.columns(2)
    with col4:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    with col5:
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])

    col6, col7 = st.columns(2)
    with col6:
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    with col7:
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    st.subheader("📄 Account & Billing")
    col8, col9 = st.columns(2)
    with col8:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    with col9:
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )

    st.subheader("💰 Tenure & Charges")
    col10, col11, col12 = st.columns(3)
    with col10:
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)
    with col11:
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=0.5
        )
    with col12:
        total_charges = st.number_input(
            "Total Charges ($)", min_value=0.0, max_value=9000.0,
            value=float(tenure * monthly_charges), step=1.0
        )

    submitted = st.form_submit_button("🔮 Predict Churn", use_container_width=True)

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if submitted:
    input_dict = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    # Ensure column order matches training-time feature order exactly
    input_df = pd.DataFrame([input_dict])[metadata["feature_columns"]]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.divider()
    st.subheader("🎯 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ This customer is **LIKELY TO CHURN** "
                 f"(probability: {probability:.1%})")
    else:
        st.success(f"✅ This customer is **LIKELY TO STAY** "
                   f"(churn probability: {probability:.1%})")

    st.progress(float(probability))
    st.caption(
        f"Churn probability: {probability:.1%} "
        f"| Model used: {metadata['best_model_name']}"
    )

    with st.expander("See the exact input sent to the model"):
        st.dataframe(input_df.T.rename(columns={0: "Value"}))

st.divider()
st.caption(
    "Built with scikit-learn + Streamlit | Model tuned via GridSearchCV | "
    "Dataset: IBM Telco Customer Churn (public, free)"
)
