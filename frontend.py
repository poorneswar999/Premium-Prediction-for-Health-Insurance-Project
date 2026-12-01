import joblib
import pandas as pd
import streamlit as st # to build frontend
from pathlib import Path # help to acess the files in a path

#BASE =  ML_PROJECT
BASE = Path(__file__).parent # to get the path of parent folder


# download the model and scaler from artifacts folder
model = joblib.load(BASE/"artifacts"/"model.joblib") # load the model
scaler_data = joblib.load(BASE/"artifacts"/"scaler.joblib") # loading the scaler data = scaler & cols_to_scale
scaler = scaler_data["scaler"] # get the scaler
scale_cols = scaler_data["cols_to_scale"] # get the columns to scale


categories = { 
    "Insurance_Plan": {'Bronze': 0, 'Silver': 1, 'Gold': 2},
    "Gender": {'Male': 1, 'Female': 0},
    "Region": {'Northwest': 1, 'Southeast': 2, 'Northeast': 0, 'Southwest': 3},                                                                 
    "BMI_Category": {'Normal': 0, 'Obesity': 1, 'Overweight': 2, 'Underweight': 3},
    "Medical History": {
                'Diabetes' : 6,
                'High blood pressure' : 6,
                'Heart disease' : 8,
                'Thyroid' : 5,
                'No Disease' : 0,
                'Diabetes & High blood pressure' : 12,
                'High blood pressure & Heart disease' : 14,
                'Diabetes & Heart disease' : 14,
                'Diabetes & Thyroid' : 11
},
     "Smoking_Status": {'No Smoking': (0,0), 'Regular': (0,1), 'Occasional': (1,0)} ,
     "Employment_Status": {'Salaried': (1,0), 'Self-Employed': (0,1), 'Freelancer': (0,0)}
}

# Input -> convert category to numeric -> scale the values -> predict the output

st.title("Premium Prediction for Life Insurance")
with st.form("input"):
     age = st.number_input("Age", min_value = 18, max_value = 100, value = 20)
     region = st.selectbox("Region", categories["Region"])
     dependants = st.number_input("Number of Dependents", min_value = 0, max_value = 5, value = 0)
     bmi = st.selectbox("BMI Category", categories["BMI_Category"])
     income = st.number_input("Income", min_value = 0, max_value = 100, value = 10)
     history = st.selectbox("Medical History", categories["Medical History"])
     plan = st.selectbox("Insurance Plan", categories["Insurance_Plan"])
     gender = st.selectbox("Gender", categories["Gender"])
     smoking = st.selectbox("Smoking Status", categories["Smoking_Status"])
     employment = st.selectbox("Employment Status", categories["Employment_Status"])
     submitted = st.form_submit_button("Submit the details")

# convert the user input into a dataframe format such a way that your ML model understand it
if submitted:
     data_df = pd.DataFrame({
           "Age": [age],
           "Region": categories["Region"][region],
           "Number Of Dependants": dependants,
           "BMI_Category": categories["BMI_Category"][bmi],
           "Income_Lakhs": income,
           "Medical History": categories["Medical History"][history],
           "Insurance_Plan": categories["Insurance_Plan"][plan],
           "Gender_Male": categories["Gender"][gender],
           "Smoking_Status_Occasional": categories["Smoking_Status"][smoking][0],
           "Smoking_Status_Regular": categories["Smoking_Status"][smoking][1],
           "Employment_Status_Salaried": categories["Employment_Status"][employment][0],
           "Employment_Status_Self-Employed": categories["Employment_Status"][employment][1]
      })
     
     data_df[scale_cols] = scaler.transform(data_df[scale_cols])
     predicted_premium = model.predict(data_df)
     st.success(f"Premium need to pay :  {predicted_premium[0]:.2f}")
