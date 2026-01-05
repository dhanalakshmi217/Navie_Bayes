import streamlit as st
import pickle
import numpy as np

# -----------------------------
# Load trained model
# -----------------------------
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# -----------------------------
# Streamlit Page Settings
# -----------------------------
st.set_page_config(
    page_title="Bank Churn Prediction",
    layout="centered"
)

st.title("🏦 Bank Churn Prediction App")
st.write("Predict whether a bank customer will churn or not")

st.divider()

# -----------------------------
# User Input (Safe input)
# -----------------------------
age = st.number_input(
    "Customer Age",
    min_value=18,
    max_value=100,
    value=45
)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):

    try:
        # 🔥 Get feature count directly from model
        n_features = model.n_features_in_

        # Create input with correct shape
        input_data = np.zeros((1, n_features))

        # Assume AGE was first column during training
        input_data[0, 0] = age

        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error("❌ Customer is likely to CHURN")
        else:
            st.success("✅ Customer is NOT likely to churn")

    except Exception as e:
        st.warning("⚠️ Prediction failed")
        st.text(e)
