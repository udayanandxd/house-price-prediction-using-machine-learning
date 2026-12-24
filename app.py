import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.pkl")
st.title("House Price Prediction")

values = {}
for col in model.feature_names_in_:
    values[col] = st.number_input(col, value=0.0)

if st.button("Predict"):
    data = pd.DataFrame([values])
    price = model.predict(data)[0]
    st.success(f"Predicted price: {price:,.2f}")


