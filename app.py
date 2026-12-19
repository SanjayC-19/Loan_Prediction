
import streamlit as st
import pandas as pd
import joblib

# Load trained model
data = joblib.load("model/loan_model.pkl")

model = data["model"]
encoder = data["encoder"]

st.set_page_config(
    page_title="LoanWise",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 LoanWise")
st.subheader("Smart Loan Prediction System")

st.write(
    "Enter your details below to predict your loan eligibility."
)

# Applicant details
with st.form("loan_form"):

    st.subheader("Applicant Information")

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=25
    )

    income = st.number_input(
        "Annual Income (₹)",
        min_value=0.0,
        value=50000.0
    )

    loan_amount = st.number_input(
        "Loan Amount (₹)",
        min_value=0.0,
        value=150000.0
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=850,
        value=700
    )

    employment_type = st.selectbox(
        "Employment Type",
        ["Salaried", "Self-Employed", "Unemployed"]
    )

    submit = st.form_submit_button(
        "Predict Loan Eligibility",
        use_container_width=True
    )

if submit:

    # Encode employment type
    encoded_emp = encoder.transform(
        [employment_type]
    )[0]

    # Prepare input in training feature order
    input_data = pd.DataFrame([{
        "Age": age,
        "Income": income,
        "Loan_Amount": loan_amount,
        "Credit_Score": credit_score,
        "Employment_Type": encoded_emp
    }])

    # Prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Loan Predicted: APPROVED")
    else:
        st.error("Loan Predicted: DENIED")

    st.metric(
        "Model Approval Probability",
        f"{probability:.2%}"
    )

    st.caption(
        "This is an educational ML prediction, "
        "not an actual bank approval decision."
    )
