import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.pkl")
st.title("House Price Prediction")

columns = list(model.feature_names_in_)

# find the text columns and their allowed values
choices = {}
for step in model.named_steps.values():
    if hasattr(step, "transformers_"):
        for name, trans, cols in step.transformers_:
            parts = [s for _, s in trans.steps] if hasattr(trans, "steps") else [trans]
            for part in parts:
                if hasattr(part, "categories_"):
                    for col, cats in zip(cols, part.categories_):
                        if not isinstance(col, str):
                            col = columns[col]
                        choices[col] = [c for c in cats if pd.notna(c)]

values = {}
for col in columns:
    if col in choices:
        values[col] = st.selectbox(col, choices[col])
    else:
        values[col] = st.number_input(col, value=0.0)

if st.button("Predict"):
    data = pd.DataFrame([values])
    price = model.predict(data)[0]
    st.success(f"Predicted price: {price:,.2f}")
