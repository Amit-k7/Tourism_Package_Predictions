import streamlit as st
import pandas as pd
import json
import joblib
from huggingface_hub import hf_hub_download

# -----------------------------------------------------------------------
# Load model + training column list from the Hugging Face model repo
# -----------------------------------------------------------------------
REPO_ID = "AmitK7/Tourism_Pkg_Pred_model"

model_path = hf_hub_download(repo_id=REPO_ID, filename="best_tourism_package_model_v1.joblib")

model = joblib.load(model_path)

st.title("Tourism Package Purchase Prediction")
st.write("Enter customer details below to predict whether they are likely to purchase the tourism package.")

# -----------------------------------------------------------------------
# User input — raw fields, matching the original (pre-encoding) dataset
# -----------------------------------------------------------------------
age = st.number_input("Age", min_value=18, max_value=65, value=35)
type_of_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
city_tier = st.selectbox("City Tier", [1, 2, 3])
duration_of_pitch = st.number_input("Duration of Pitch (minutes)", min_value=0.0, max_value=120.0, value=15.0, step=1.0)
occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
gender = st.selectbox("Gender", ["Male", "Female"])
num_person_visiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=2)
num_followups = st.number_input("Number of Followups", min_value=0.0, max_value=10.0, value=3.0, step=1.0)
product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
preferred_property_star = st.selectbox("Preferred Property Star", [3.0, 4.0, 5.0])
marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced"])
num_trips = st.number_input("Number of Trips (per year)", min_value=0.0, max_value=20.0, value=3.0, step=1.0)
passport = st.selectbox("Has Passport?", ["Yes", "No"])
pitch_satisfaction_score = st.selectbox("Pitch Satisfaction Score", [1, 2, 3, 4, 5])
own_car = st.selectbox("Owns a Car?", ["Yes", "No"])
num_children_visiting = st.number_input("Number of Children Visiting (age < 5)", min_value=0.0, max_value=5.0, value=0.0, step=1.0)
designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
monthly_income = st.number_input("Monthly Income", min_value=0.0, max_value=100000.0, value=22000.0, step=500.0)

# -----------------------------------------------------------------------
# Assemble raw input into a DataFrame (one row)
# -----------------------------------------------------------------------
input_data = pd.DataFrame([{
    'Age': age,
    'TypeofContact': type_of_contact,
    'CityTier': city_tier,
    'DurationOfPitch': duration_of_pitch,
    'Occupation': occupation,
    'Gender': gender,
    'NumberOfPersonVisiting': num_person_visiting,
    'NumberOfFollowups': num_followups,
    'ProductPitched': product_pitched,
    'PreferredPropertyStar': preferred_property_star,
    'MaritalStatus': marital_status,
    'NumberOfTrips': num_trips,
    'Passport': 1 if passport == "Yes" else 0,
    'PitchSatisfactionScore': pitch_satisfaction_score,
    'OwnCar': 1 if own_car == "Yes" else 0,
    'NumberOfChildrenVisiting': num_children_visiting,
    'Designation': designation,
    'MonthlyIncome': monthly_income,
}])

# -----------------------------------------------------------------------
# Apply the SAME preprocessing steps as prep.py, so the encoded columns
# line up with what the model was trained on.
# -----------------------------------------------------------------------

# Create the same 5-year AgeGroup bins as prep.py, then drop Age
bins = [18, 24, 29, 34, 39, 44, 49, 54, 59, 65]
labels = ['18-24', '25-29', '30-34', '35-39', '40-44', '45-49', '50-54', '55-59', '60-65']
input_data['AgeGroup'] = pd.cut(
    input_data['Age'], bins=bins, labels=labels, include_lowest=True
).astype(str)
input_data = input_data.drop(columns=['Age'])
 
# Identify binary vs multi-category columns, same logic as prep.py.
# NOTE: with a single row, nunique() == 2 can never be true here, so we
# can't reliably auto-detect "binary" columns from one row alone. Instead
# we hardcode the columns prep.py treated as binary (Gender after the
# Fe Male fix has 2 categories; MaritalStatus after the Unmarried merge has
# 3, so it goes through one-hot, not label encoding).
binary_cols = ['Gender']
non_binary_cols = ['TypeofContact', 'Occupation', 'ProductPitched', 'MaritalStatus', 'Designation', 'AgeGroup']
 
# Label-encode binary columns (alphabetical: Female=0, Male=1 — matches
# sklearn's LabelEncoder default ordering on ['Female', 'Male'])
input_data['Gender'] = input_data['Gender'].map({'Female': 0, 'Male': 1})
 
# One-hot encode the multi-category columns
input_data = pd.get_dummies(input_data, columns=non_binary_cols, dtype=int)

# -----------------------------------------------------------------------
# Predict
# -----------------------------------------------------------------------
if st.button("Predict Package Purchase"):
    prediction = model.predict(input_data)[0]
    result = "Likely to Purchase" if prediction == 1 else "Unlikely to Purchase"
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}**")
