import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
# from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
import os
import joblib

# check if the model file does not exist then make it
MODEL_FILE  = "model.pkl"

if not os.path.exists(MODEL_FILE):
    # Loading the dataset
    df = pd.read_csv("housing.csv")

    # drop the column median_income
    df.drop(columns = ['median_income'],inplace=True)

    # we need to apply the standard scaling on the Columns except median_house value
    columns = ['housing_median_age', 'total_rooms',
        'total_bedrooms', 'population', 'households']

    scaler = StandardScaler()

    # now loop and fit the scaling on all of the above
    for col in columns:
        df[col] = scaler.fit_transform(df[[col]])

    # Handling the Missing values using the Imputer
    imp = SimpleImputer(strategy = 'median')

    # now fit transform the total_bedrooms column
    df['total_bedrooms'] = imp.fit_transform(df[['total_bedrooms']])

    # Now perform the one hot encoding on the Ocean_proximity Column
    ohe = OneHotEncoder(sparse_output = False,handle_unknown='ignore')

    # testing on the copy of the categorial values
    df_cat = df[['ocean_proximity']].copy()

    # now applying it
    df_cat_values = ohe.fit_transform(df[['ocean_proximity']])

    # now converting the df_cat directly into the dataframe
    df_cat_values = pd.DataFrame(df_cat_values,columns=['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN'])

    # Now merge these columns into the original dataframe
    df.drop(columns =[ 'ocean_proximity'],inplace=True)
    columns = ['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']

    # now loop and add these columns into the main dataframne
    for col in columns :
        df[col] = df_cat_values[col]


    # Spliting the data into the labels and output
    columns = ['longitude', 'latitude', 'housing_median_age', 'total_rooms',
        'total_bedrooms', 'population', 'households',
        '<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN']

    x = df[columns].copy()
    y = df['median_house_value'].copy()

    # spliting the testing and the training data
    x_train,x_test,y_train,y_test = train_test_split(x,y,random_state=42,test_size=0.20)


    # testing the random forest regressor
    fr = RandomForestRegressor()
    fr.fit(x_train,y_train)

    # now the model is trained so save it simply
    joblib.dump(fr,MODEL_FILE)
    print("Model Saved ")

else:

    # we just need to predict the values
    # we assume that the data given is always in the correct form

    # load the model file
    model = joblib.load(MODEL_FILE)

    input_data = pd.read_csv("input.csv")
    
    # make the predictions
    predictions = model.predict(input_data)

    # save the predictions by making a new column in the input data itself
    input_data['median_house_value'] = predictions

    # now save the predictions to the new csv file
    input_data.to_csv("output.csv",index = False)
    print("Output saved to file Output.csv ")    