import streamlit as st
st.set_page_config(page_title="House Price Predictor", layout="wide")

import pandas as pd
import numpy as np
import joblib

st.title("House Price Forecasting with Linear Regression")

# Load model and columns
model = joblib.load("linear_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.subheader("Enter House Details")

input_data = {}

for col in model_columns:
    input_data[col] = st.number_input(f"{col}", value=0.0)

input_df = pd.DataFrame([input_data])

if st.button("Predict Price"):
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated House Price: ${prediction:,.2f}")

st.markdown("---")
st.subheader("About This App")
st.write("""
This Streamlit application uses a Linear Regression model trained on the 
King County House Sales dataset to predict house prices.
""")
