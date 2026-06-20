import streamlit as st
import pandas as pd
import pickle


st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")


try:
    model = pickle.load(open('RandomForestModel.pkl', 'rb'))
    car = pd.read_csv('Cleaned_Car_data.csv')
except Exception as e:
    st.error("Error loading model or data. Please run 'train_model.py' first!")
    st.stop()

# --- UI Header ---
st.title("🚗 Machine Learning Car Price Predictor")
st.markdown("Predict the resale value of your car using an ML model trained on historical data. By **[Your Name]** for Internpe.")
st.write("---")

# --- User Inputs ---
col1, col2 = st.columns(2)

with col1:
    # Company Select
    companies = sorted(car['company'].unique())
    company = st.selectbox("1. Select Car Brand", companies)

with col2:
    # Car Model Select (Filter based on selected company)
    car_models = sorted(car[car['company'] == company]['name'].unique())
    name = st.selectbox("2. Select Car Model", car_models)

col3, col4 = st.columns(2)

with col3:
    # Year Select
    years = sorted(car['year'].unique(), reverse=True)
    year = st.selectbox("3. Year of Purchase", years)

with col4:
    # Fuel Type Select
    fuel_types = car['fuel_type'].unique()
    fuel_type = st.selectbox("4. Select Fuel Type", fuel_types)

# KMS Driven
kms_driven = st.number_input("5. Kilometers Driven", min_value=0, max_value=500000, value=25000, step=1000)

st.write("---")

# --- Prediction Button ---
if st.button("🔮 Predict Estimated Price", use_container_width=True):
    # Prepare input for model
    input_data = pd.DataFrame(
        columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'],
        data=[[name, company, year, kms_driven, fuel_type]]
    )
    
    # Run prediction
    with st.spinner("Analyzing data..."):
        prediction = model.predict(input_data)[0]
    
    # Show result
    st.success("Prediction Complete!")
    st.markdown(f"<h2 style='text-align: center; color: #4CAF50;'>Estimated Value: ₹ {int(prediction):,}</h2>", unsafe_allow_html=True)
    st.balloons()