import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parent / "house_price_model.pkl")

try:
    model = load_model()
except (FileNotFoundError, ImportError, AttributeError, ValueError) as exc:
    st.error("The saved model could not be loaded. Check the model artifact and scikit-learn version.")
    st.stop()

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Enter the property details to estimate the house price.")

# User inputs
square_footage = st.number_input(
    "Square Footage",
    min_value=503,
    max_value=4999,
    value=2000
)

num_bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=5,
    value=3
)

num_bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=3,
    value=2
)

year_built = st.number_input(
    "Year Built",
    min_value=1950,
    max_value=2022,
    value=2000
)

lot_size = st.number_input(
    "Lot Size",
    min_value=0.0,
    max_value=5.0,
    value=2.5
)

garage_size = st.number_input(
    "Garage Size",
    min_value=0,
    max_value=2,
    value=1
)

neighborhood_quality = st.number_input(
    "Neighborhood Quality",
    min_value=1,
    max_value=10,
    value=5
)

if st.button("Predict House Price"):

    input_data = pd.DataFrame([[
        square_footage,
        num_bedrooms,
        num_bathrooms,
        year_built,
        lot_size,
        garage_size,
        neighborhood_quality
    ]], columns=[
        "Square_Footage",
        "Num_Bedrooms",
        "Num_Bathrooms",
        "Year_Built",
        "Lot_Size",
        "Garage_Size",
        "Neighborhood_Quality"
    ])

    prediction = model.predict(input_data)[0]

    st.success(
        f"🏠 Estimated House Price: ${prediction:,.2f}"
    )