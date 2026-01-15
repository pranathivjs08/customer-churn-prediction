import streamlit as st
import numpy as np
import joblib

st.title("Customer Churn Prediction App")

st.write("Enter customer details to predict churn probability.")

tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.slider("Monthly Charges", 0.0, 200.0, 70.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

# Simple encoding
contract_map = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}

input_data = np.array([[tenure, monthly_charges, contract_map[contract]]])

if st.button("Predict Churn"):
    # Dummy logic placeholder
    churn_prob = min(0.95, monthly_charges / 200)
    st.write(f"Churn Probability: {churn_prob:.2f}")

    if churn_prob > 0.5:
        st.error("Customer is likely to churn")
    else:
        st.success("Customer is likely to stay")
