import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load("xgb_churn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Customer Churn Prediction App")
st.write("Predict customer churn probability using a trained XGBoost model.")

# ----------------------------
# User Inputs
# ----------------------------
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.slider("Monthly Charges", 0.0, 200.0, 70.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment_method = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)

# ----------------------------
# Create input dataframe
# ----------------------------
input_dict = {
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "Contract_One year": 1 if contract == "One year" else 0,
    "Contract_Two year": 1 if contract == "Two year" else 0,
    "InternetService_Fiber optic": 1 if internet_service == "Fiber optic" else 0,
    "InternetService_No": 1 if internet_service == "No" else 0,
    "PaymentMethod_Electronic check": 1 if payment_method == "Electronic check" else 0,
    "PaymentMethod_Mailed check": 1 if payment_method == "Mailed check" else 0,
    "PaymentMethod_Bank transfer (automatic)": 1 if payment_method == "Bank transfer (automatic)" else 0,
    "PaymentMethod_Credit card (automatic)": 1 if payment_method == "Credit card (automatic)" else 0,
}

input_df = pd.DataFrame([input_dict])

# ----------------------------
# Align with training features
# ----------------------------
model_features = model.get_booster().feature_names
for col in model_features:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[model_features]

# Scale input
input_scaled = scaler.transform(input_df)

# ----------------------------
# Prediction
# ----------------------------
if st.button("Predict Churn"):
    prob = model.predict_proba(input_scaled)[0][1]

    st.subheader(f"Churn Probability: {prob:.2f}")

    if prob > 0.5:
        st.error("Customer is likely to churn ❌")
    else:
        st.success("Customer is likely to stay ✅")
