import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import pickle

print("1. Loading Dataset...")
# CSV file ko load kar rahe hain
car = pd.read_csv(r"C:\Users\musaf\Desktop\INTERNPE\Car Price Project\quikr_car.csv")

print("2. Cleaning Data...")
# Step 1: Year column ko theek karna (Sirf numbers rakhna)
car = car[car['year'].str.isnumeric()]
car['year'] = car['year'].astype(int)

# Step 2: Price column se 'Ask For Price' hatana aur commas remove karna
car = car[car['Price'] != 'Ask For Price']
car['Price'] = car['Price'].str.replace(',', '').astype(int)

# Step 3: Kms_driven se 'kms' aur commas hatana
car['kms_driven'] = car['kms_driven'].str.split(' ').str.get(0).str.replace(',', '')
car = car[car['kms_driven'].str.isnumeric()]
car['kms_driven'] = car['kms_driven'].astype(int)

# Step 4: Fuel type mein jahan data nahi hai usko hatana
car = car[~car['fuel_type'].isna()]

# Step 5: Car ke naam bahut lambe hain, toh sirf shuru ke 3 words rakhna
car['name'] = car['name'].str.split(' ').str.slice(0, 3).str.join(' ')

# Reset Index aur outliers hatana (Ek car 85 lakh ki thi, usko hata diya taaki model distract na ho)
car = car.reset_index(drop=True)
car = car[car['Price'] < 6000000].reset_index(drop=True)

# Cleaned data ko ek nayi file mein save kar lena app mein use karne ke liye
car.to_csv('Cleaned_Car_data.csv', index=False)
print("Data Cleaned successfully and saved to 'Cleaned_Car_data.csv'")

print("3. Training Machine Learning Model...")
# Features (X) aur Target Variable (y) ko alag karna
X = car[['name', 'company', 'year', 'kms_driven', 'fuel_type']]
y = car['Price']

# Data ko train aur test sets mein baantna (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=433)

# Categorical data (Words) ko numbers mein convert karne ke liye OneHotEncoder
ohe = OneHotEncoder()
ohe.fit(X[['name', 'company', 'fuel_type']])

# Transformer pipeline banana
column_trans = make_column_transformer(
    (OneHotEncoder(categories=ohe.categories_), ['name', 'company', 'fuel_type']), 
    remainder='passthrough'
)

# Random Forest Regressor algorithm use kar rahe hain
rf = RandomForestRegressor(n_estimators=100, random_state=42)

# Ek pipeline banana jo pehle data convert karegi fir model mein daalegi
pipe = make_pipeline(column_trans, rf)

# Model ko train karna
pipe.fit(X_train, y_train)

print("4. Saving Model...")
# Train kiye hue model ko save karna taaki app.py mein use kar sakein
pickle.dump(pipe, open('RandomForestModel.pkl', 'wb'))
print("✅ Model Trained and Saved Successfully as 'RandomForestModel.pkl'!")