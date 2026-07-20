import streamlit as st
import pandas as pd
import joblib

# ----------------------------
# Load Model
# ----------------------------

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")

st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 California House Price Prediction")

st.write("Enter the details below.")

longitude = st.number_input("Longitude", value=-122.23)

latitude = st.number_input("Latitude", value=37.88)

housing_median_age = st.number_input("Housing Median Age", value=41)

total_rooms = st.number_input("Total Rooms", value=880)

total_bedrooms = st.number_input("Total Bedrooms", value=129)

population = st.number_input("Population", value=322)

households = st.number_input("Households", value=126)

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

if st.button("Predict House Price"):

    numerical = pd.DataFrame(
        [[housing_median_age,
          total_rooms,
          total_bedrooms,
          population,
          households]],
        columns=[
            "housing_median_age",
            "total_rooms",
            "total_bedrooms",
            "population",
            "households"
        ]
    )

    numerical = scaler.transform(numerical)

    numerical = pd.DataFrame(
        numerical,
        columns=[
            "housing_median_age",
            "total_rooms",
            "total_bedrooms",
            "population",
            "households"
        ]
    )

    cat = encoder.transform([[ocean]])

    cat = pd.DataFrame(
        cat,
        columns=encoder.get_feature_names_out(["ocean_proximity"])
    )

    final = pd.concat(
        [
            pd.DataFrame(
                [[longitude, latitude]],
                columns=["longitude", "latitude"]
            ),
            numerical,
            cat
        ],
        axis=1
    )

    prediction = model.predict(final)

    st.success(f"Estimated House Price: ${prediction[0]:,.2f}")