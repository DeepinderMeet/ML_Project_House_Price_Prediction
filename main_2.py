import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

MODEL_FILE = "model.pkl"

if not os.path.exists(MODEL_FILE):

    # -----------------------------
    # Load Dataset
    # -----------------------------
    df = pd.read_csv("housing.csv")

    # Drop unwanted column
    df.drop(columns=["median_income"], inplace=True)

    # -----------------------------
    # Handle Missing Values
    # -----------------------------
    imp = SimpleImputer(strategy="median")
    df["total_bedrooms"] = imp.fit_transform(df[["total_bedrooms"]])

    # -----------------------------
    # Standard Scaling
    # -----------------------------
    numerical_columns = [
        "housing_median_age",
        "total_rooms",
        "total_bedrooms",
        "population",
        "households"
    ]

    scaler = StandardScaler()

    df[numerical_columns] = scaler.fit_transform(df[numerical_columns])

    # -----------------------------
    # One Hot Encoding
    # -----------------------------
    encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore"
    )

    encoded = encoder.fit_transform(df[["ocean_proximity"]])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(["ocean_proximity"])
    )

    df.drop(columns=["ocean_proximity"], inplace=True)

    df = pd.concat(
        [df.reset_index(drop=True), encoded_df],
        axis=1
    )

    # -----------------------------
    # Prepare Features
    # -----------------------------
    x = df.drop(columns=["median_house_value"])

    y = df["median_house_value"]

    # -----------------------------
    # Train Test Split
    # -----------------------------
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42
    )

    # -----------------------------
    # Train Model
    # -----------------------------
    model = RandomForestRegressor(random_state=42)

    model.fit(x_train, y_train)

    # -----------------------------
    # Save Everything
    # -----------------------------
    joblib.dump(model, "model.pkl")

    joblib.dump(scaler, "scaler.pkl")

    joblib.dump(encoder, "encoder.pkl")

    print("Model Saved Successfully!")

else:

    print("Model already exists.")