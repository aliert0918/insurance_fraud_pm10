import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# Set page configuration
st.set_page_config(
    page_title="Insurance Claim Prediction",
    page_icon="🛡️",
    layout="wide"
)

# -----------------------------------------------------------------------------
# 1. CONSTANTS & CONFIGURATION
# -----------------------------------------------------------------------------

MODEL_FILE = 'threshold_tuned_xgboost_FOR_DEPLOYMENT_20251209_14_51.pkl'

# Column order expected by the model (from column_names.txt)
COLUMN_ORDER = [
    'Month', 'WeekOfMonth', 'DayOfWeek', 'Make', 'AccidentArea', 
    'DayOfWeekClaimed', 'MonthClaimed', 'WeekOfMonthClaimed', 'Sex', 
    'MaritalStatus', 'Age', 'Fault', 'PolicyType', 'VehicleCategory', 
    'VehiclePrice', 'PolicyNumber', 'RepNumber', 'Deductible', 
    'DriverRating', 'Days_Policy_Accident', 'Days_Policy_Claim', 
    'PastNumberOfClaims', 'AgeOfVehicle', 'AgeOfPolicyHolder', 
    'PoliceReportFiled', 'WitnessPresent', 'AgentType', 
    'NumberOfSuppliments', 'AddressChange_Claim', 'NumberOfCars', 
    'Year', 'BasePolicy'
]

# Categorical Options (from kolom_kategori_unique_values.csv)
OPTIONS = {
    'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
    'DayOfWeek': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
    'Make': ['Honda', 'Toyota', 'Ford', 'Mazda', 'Chevrolet', 'Pontiac', 'Accura', 'Dodge', 'Mercury', 'Jaguar', 'Nisson', 'VW', 'Saab', 'Saturn', 'Porche', 'BMW', 'Mecedes', 'Ferrari', 'Lexus'],
    'AccidentArea': ['Urban', 'Rural'],
    'DayOfWeekClaimed': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday', '0'],
    'MonthClaimed': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec', '0'],
    'Sex': ['Female', 'Male'],
    'MaritalStatus': ['Single', 'Married', 'Widow', 'Divorced'],
    'Fault': ['Policy Holder', 'Third Party'],
    'PolicyType': ['Sport - Liability', 'Sport - Collision', 'Sedan - Liability', 'Utility - All Perils', 'Sedan - All Perils', 'Sedan - Collision', 'Utility - Collision', 'Utility - Liability', 'Sport - All Perils'],
    'VehicleCategory': ['Sport', 'Utility', 'Sedan'],
    'VehiclePrice': ['less than 20000', '20000 to 29000', '30000 to 39000', '40000 to 59000', '60000 to 69000', 'more than 69000'],
    'Days_Policy_Accident': ['none', '1 to 7', '8 to 15', '15 to 30', 'more than 30'],
    'Days_Policy_Claim': ['none', '8 to 15', '15 to 30', 'more than 30'],
    'PastNumberOfClaims': ['none', '1', '2 to 4', 'more than 4'],
    'AgeOfVehicle': ['new', '2 years', '3 years', '4 years', '5 years', '6 years', '7 years', 'more than 7'],
    'AgeOfPolicyHolder': ['16 to 17', '18 to 20', '21 to 25', '26 to 30', '31 to 35', '36 to 40', '41 to 50', '51 to 65', 'over 65'],
    'PoliceReportFiled': ['No', 'Yes'],
    'WitnessPresent': ['No', 'Yes'],
    'AgentType': ['External', 'Internal'],
    'NumberOfSuppliments': ['none', '1 to 2', '3 to 5', 'more than 5'],
    'AddressChange_Claim': ['no change', 'under 6 months', '1 year', '2 to 3 years', '4 to 8 years'],
    'NumberOfCars': ['1 vehicle', '2 vehicles', '3 to 4', '5 to 8', 'more than 8'],
    'BasePolicy': ['Liability', 'Collision', 'All Perils']
}

# Numerical Ranges (from kolom_numerik_range.csv) - Used for validation/step
RANGES = {
    'WeekOfMonth': (1, 5),
    'WeekOfMonthClaimed': (1, 5),
    'Age': (0, 80),
    'PolicyNumber': (1, 20000), # Expanded max slightly for safety
    'RepNumber': (1, 16),
    'Deductible': (300, 700),
    'DriverRating': (1, 4),
    'Year': (1994, 1996)
}

# -----------------------------------------------------------------------------
# 2. UTILITY FUNCTIONS
# -----------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """Loads the pre-trained model pipeline."""
    if not os.path.exists(MODEL_FILE):
        st.error(f"Model file '{MODEL_FILE}' not found. Please ensure it is in the same directory.")
        return None
    return joblib.load(MODEL_FILE)

def user_input_features():
    """Creates the sidebar/form for user input."""
    
    inputs = {}

    st.write("### 📝 Enter Claim Details")
    
    with st.form("prediction_form"):
        
        # --- GROUP 1: Policy Holder Demographics ---
        st.subheader("1. Policy Holder Demographics")
        c1, c2, c3 = st.columns(3)
        with c1:
            inputs['Sex'] = st.selectbox("Sex", OPTIONS['Sex'])
            inputs['MaritalStatus'] = st.selectbox("Marital Status", OPTIONS['MaritalStatus'])
        with c2:
            inputs['Age'] = st.number_input("Age", min_value=RANGES['Age'][0], max_value=RANGES['Age'][1], value=38)
            inputs['AgeOfPolicyHolder'] = st.selectbox("Age Group of Policy Holder", OPTIONS['AgeOfPolicyHolder'], index=4)
        with c3:
            inputs['DriverRating'] = st.slider("Driver Rating", RANGES['DriverRating'][0], RANGES['DriverRating'][1], 2)

        st.markdown("---")

        # --- GROUP 2: Vehicle Information ---
        st.subheader("2. Vehicle Information")
        c1, c2, c3 = st.columns(3)
        with c1:
            inputs['Make'] = st.selectbox("Car Make", OPTIONS['Make'])
            inputs['VehicleCategory'] = st.selectbox("Vehicle Category", OPTIONS['VehicleCategory'])
        with c2:
            inputs['VehiclePrice'] = st.selectbox("Vehicle Price", OPTIONS['VehiclePrice'], index=1)
            inputs['AgeOfVehicle'] = st.selectbox("Age of Vehicle", OPTIONS['AgeOfVehicle'], index=6)
        with c3:
            inputs['NumberOfCars'] = st.selectbox("Number of Cars", OPTIONS['NumberOfCars'])

        st.markdown("---")

        # --- GROUP 3: Policy Details ---
        st.subheader("3. Policy Details")
        c1, c2, c3 = st.columns(3)
        with c1:
            inputs['PolicyType'] = st.selectbox("Policy Type", OPTIONS['PolicyType'], index=2)
            inputs['BasePolicy'] = st.selectbox("Base Policy", OPTIONS['BasePolicy'])
        with c2:
            inputs['Deductible'] = st.selectbox("Deductible", [300, 400, 500, 700], index=1) # Using known discrete values usually found in insurance
            inputs['AgentType'] = st.selectbox("Agent Type", OPTIONS['AgentType'])
        with c3:
            inputs['PolicyNumber'] = st.number_input("Policy Number (ID)", min_value=1, value=1000)
            inputs['RepNumber'] = st.number_input("Rep Number", min_value=RANGES['RepNumber'][0], max_value=RANGES['RepNumber'][1], value=8)

        st.markdown("---")

        # --- GROUP 4: Accident Details ---
        st.subheader("4. Accident Details")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            inputs['Month'] = st.selectbox("Accident Month", OPTIONS['Month'])
            inputs['Year'] = st.number_input("Accident Year", min_value=1990, max_value=2025, value=1994)
        with c2:
            inputs['WeekOfMonth'] = st.number_input("Week of Month", RANGES['WeekOfMonth'][0], RANGES['WeekOfMonth'][1], 3)
            inputs['DayOfWeek'] = st.selectbox("Day of Accident", OPTIONS['DayOfWeek'])
        with c3:
            inputs['AccidentArea'] = st.selectbox("Accident Area", OPTIONS['AccidentArea'])
            inputs['Fault'] = st.selectbox("Fault", OPTIONS['Fault'])
        with c4:
            inputs['WitnessPresent'] = st.selectbox("Witness Present?", OPTIONS['WitnessPresent'])
            inputs['PoliceReportFiled'] = st.selectbox("Police Report Filed?", OPTIONS['PoliceReportFiled'])

        st.markdown("---")

        # --- GROUP 5: Claim Specifics ---
        st.subheader("5. Claim Specifics")
        c1, c2, c3 = st.columns(3)
        with c1:
            inputs['MonthClaimed'] = st.selectbox("Month Claimed", OPTIONS['MonthClaimed'])
            inputs['WeekOfMonthClaimed'] = st.number_input("Week of Month Claimed", RANGES['WeekOfMonthClaimed'][0], RANGES['WeekOfMonthClaimed'][1], 3)
            inputs['DayOfWeekClaimed'] = st.selectbox("Day of Week Claimed", OPTIONS['DayOfWeekClaimed'])
        with c2:
            inputs['Days_Policy_Accident'] = st.selectbox("Days: Policy to Accident", OPTIONS['Days_Policy_Accident'], index=4)
            inputs['Days_Policy_Claim'] = st.selectbox("Days: Policy to Claim", OPTIONS['Days_Policy_Claim'], index=3)
            inputs['AddressChange_Claim'] = st.selectbox("Address Change History", OPTIONS['AddressChange_Claim'])
        with c3:
            inputs['PastNumberOfClaims'] = st.selectbox("Past Number of Claims", OPTIONS['PastNumberOfClaims'])
            inputs['NumberOfSuppliments'] = st.selectbox("Number of Supplements", OPTIONS['NumberOfSuppliments'])

        st.markdown("---")
        
        # Submit Button
        submitted = st.form_submit_button("🛡️ Predict Claim Status")

    return submitted, inputs

# -----------------------------------------------------------------------------
# 3. MAIN APPLICATION LOGIC
# -----------------------------------------------------------------------------

def main():
    st.title("🛡️ Insurance Fraud Detection System")
    st.markdown("""
    This application uses a Machine Learning model (**Tuned XGBoost**) to assess the likelihood 
    of a claim being fraudulent based on policy, vehicle, and accident details.
    """)

    # Load Model
    model = load_model()
    if model is None:
        return

    # User Input
    submitted, input_dict = user_input_features()

    if submitted:
        # Create DataFrame
        input_df = pd.DataFrame([input_dict])

        # Ensure columns are in the exact order the model expects
        try:
            input_df = input_df[COLUMN_ORDER]
        except KeyError as e:
            st.error(f"Missing columns in input processing: {e}")
            return

        # Display Input Data Summary (Optional)
        with st.expander("View Input Data Summary"):
            st.dataframe(input_df)

        # Make Prediction
        with st.spinner("Analyzing claim details..."):
            try:
                # Prediction (0 or 1)
                prediction = model.predict(input_df)[0]
                
                # Probability (if available)
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(input_df)[0]
                    # Assuming class 1 is Fraud
                    fraud_proba = proba[1]
                else:
                    fraud_proba = None

                # Display Results
                st.markdown("## 📊 Prediction Result")
                
                # Logic assuming 1 = Fraud, 0 = Normal
                if prediction == 1:
                    st.error("⚠️ **Potential Fraud Detected**")
                    if fraud_proba is not None:
                        st.write(f"Confidence Level: **{fraud_proba:.2%}**")
                    st.warning("Recommendation: Flag this claim for further investigation by the Special Investigation Unit (SIU).")
                else:
                    st.success("✅ **Legitimate Claim**")
                    if fraud_proba is not None:
                        st.write(f"Probability of Fraud: **{fraud_proba:.2%}**")
                    st.info("Recommendation: Process claim according to standard procedures.")

            except Exception as e:
                st.error(f"An error occurred during prediction: {str(e)}")
                st.code(e)

if __name__ == "__main__":
    main()