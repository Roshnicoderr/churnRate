import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load trained model
model = pickle.load(open('../models/churn_model.pkl', 'rb'))

st.title("Banking Customer Churn Prediction System")

st.write("Enter customer details below:")

# User Inputs
credit_score = st.number_input("Credit Score", min_value=300, max_value=900)

age = st.number_input("Age", min_value=18, max_value=100)

tenure = st.number_input("Tenure", min_value=0, max_value=10)

balance = st.number_input("Balance")

num_products = st.number_input("Number of Products", min_value=1, max_value=4)

has_card = st.selectbox("Has Credit Card", [0,1])

active_member = st.selectbox("Is Active Member", [0,1])

salary = st.number_input("Estimated Salary")

germany = st.selectbox("Germany Customer", [0,1])

spain = st.selectbox("Spain Customer", [0,1])

male = st.selectbox("Male", [0,1])

# Prediction Button
if st.button("Predict Churn"):

    features = np.array([[
        credit_score,
        age,
        tenure,
        balance,
        num_products,
        has_card,
        active_member,
        salary,
        germany,
        spain,
        male
    ]])

    prediction = model.predict(features)[0]

    probability = model.predict_proba(features)[0][1]

    st.subheader(f"Churn Probability: {probability:.2f}")

    if probability < 0.3:
        st.success("Low Risk Customer")

    elif probability < 0.7:
        st.warning("Medium Risk Customer")

    else:
        st.error("High Risk Customer Likely To Churn")

        st.subheader("Retention Management Panel")

        customer_email = st.text_input("Enter Customer Email")

        form_link = "https://docs.google.com/forms/d/e/1FAIpQLSeF8EXkeHVELrBS_dmZCWSRL2FoEs-gb_zieA4iPCRBBjCH3A/viewform?usp=sharing"

        st.write("Customer Feedback Form:")
        st.write(form_link)

        if st.button("Send Form"):

            st.success(f"Retention form sent successfully to {customer_email}")

            st.write("### Email Preview")

            st.write(f'''
Dear Customer,

We value your relationship with our bank and continuously strive
to improve your banking experience.

We noticed reduced engagement recently and would appreciate
your feedback to better understand your needs.

Please fill the feedback form below:

{form_link}

Thank you for banking with us.

Regards,
Customer Retention Team
            ''')