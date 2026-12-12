"""
import pandas as pd  # type: ignore[reportMissingModuleSource]

#Data processing
patients = pd.read_csv('patients_data.csv')
diagnostics = pd.read_csv('diagnostics_data.csv')
outcomes = pd.read_csv('outcomes_data.csv')
labs = pd.read_csv('labs_data.csv') """

import streamlit as st  
import pandas as pd 
import joblib
model = joblib.load('Risk_model.ipynb')

st.title("Healthcare Risk Stratification App")

age = st.number_input("Age", min_value = 0)
 ##abnormal_labs = st.number_input('Abnormal Lab Count', min_value = 0)
length_of_stay = st.number_input("Length of Stay (days)", min_value = 0)
treatment_cost = st.number_input("Treatment Cost ($)", min_value = 0.0 )

if st.button("Predict"):
    input_data = pd.DataFrame([[age, length_of_stay, treatment_cost]], columns=['Age', 'LengthOfStay', 'TreatmentCost'])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    st.write(f"Risk Predication: {'High Risk' if prediction == 1 else 'Low Risk'}")
    st.write(f"Risk probablity: {round(probability , 2)}")
    