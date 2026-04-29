import streamlit as st
from src.pipelines.prediction_pipeline import PredictionPipeline

st.set_page_config(page_title = "California Housing Price Predictor", layout = "centered")
st.title("California Housing Price Estimator")
st.write("Enter property features to estimate value of house.")

# Numerical features
longitude = st.number_input("Longitude", value = -122.23)

latitude = st.number_input("Latitude", value = 37.88)

housing_median_age = st.number_input("Housing Median Age", value = 41)

total_rooms = st.number_input("Total Rooms", value = 880)

total_bedrooms = st.number_input("Total Bedrooms", value = 129)

population = st.number_input("Population", value = 322)

households = st.number_input("Households", value = 126)

median_income = st.number_input("Median Income", value = 8.3252)

rooms_per_house = total_rooms / households if households != 0 else 0

bedrooms_per_room = total_bedrooms / total_rooms if total_rooms != 0 else 0

# Categorical features
ocean = st.selectbox(
    "Ocean Proximity",
    [
        "<1H OCEAN",
        "INLAND",
        "ISLAND",
        "NEAR BAY",
        "NEAR OCEAN"
    ]
)

# Model input
input_data = {

    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    "rooms_per_house": rooms_per_house,
    "bedrooms_per_room": bedrooms_per_room,

    "ocean_proximity_less_than_1H_OCEAN":
        1 if ocean=="<1H OCEAN" else 0,

    "ocean_proximity_INLAND":
        1 if ocean=="INLAND" else 0,

    "ocean_proximity_ISLAND":
        1 if ocean=="ISLAND" else 0,

    "ocean_proximity_NEAR_BAY":
        1 if ocean=="NEAR BAY" else 0,

    "ocean_proximity_NEAR_OCEAN":
        1 if ocean=="NEAR OCEAN" else 0
}

# Prediction
pipeline = PredictionPipeline()

if st.button(
    "Predict House Price"
):

    prediction = pipeline.predict(
        input_data
    )

    st.success(
        f"Predicted House Value: "
        f"${prediction:,.2f}"
    )