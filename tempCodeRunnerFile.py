import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import pickle

print("1. Loading Dataset...")

car = pd.read_csv('quikr_car.csv')

print("2. Cleaning Data...")

car = car[car['year'].str.isnumeric()]
car['year'] = car['year'].astype(int)


car = car[car['Price'] != 'Ask For Price']
car['Price'] = car['Price'].str.replace(',', '').astype(int)


car['kms_driven'] = car['kms_driven'].str.split(' ').str.get(0).str.replace(',', '')
car = car[car['kms_driven'].str.isnumeric()]
car['kms_driven'] = car['kms_driven'].astype(int)


car = car[~car['fuel_type'].isna()]


car['name'] = car['name'].str.split(' ').str.slice(0, 3).str.join(' ')


car = car.reset_index(drop=True)
car = car[car['Price'] < 6000000].reset_index(drop=True)


car.to_csv('Cleaned_Car_data.csv', index=False)
print("Data Cleaned successfully and saved to 'Cleaned_Car_data.csv'")

print("3. Training Machine Learning Model...")

X = car[['name', 'company', 'year', 'kms_driven', 'fuel_type']]
y = car['Price']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=433)


ohe = OneHotEncoder()
ohe.fit(X[['name', 'company', 'fuel_type']])


column_trans = make_column_transformer(
    (OneHotEncoder(categories=ohe.categories_), ['name', 'company', 'fuel_type']), 
    remainder='passthrough'
)


rf = RandomForestRegressor(n_estimators=100, random_state=42)


pipe = make_pipeline(column_trans, rf)


pipe.fit(X_train, y_train)

print("4. Saving Model...")

pickle.dump(pipe, open('RandomForestModel.pkl', 'wb'))
print("✅ Model Trained and Saved Successfully as 'RandomForestModel.pkl'!")