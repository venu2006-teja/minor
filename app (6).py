import streamlit as st
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

# Set page config for a wider layout and descriptive title
st.set_page_config(page_title="Professional Salary Predictor", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for enhanced styling and alignment
st.markdown("""
<style>
/* General Body and App Background Styling */
body {
    background: linear-gradient(to right, #eaf2f8, #f8f9fa); /* Soft, light blue to white gradient */
    font-family: 'Segoe UI', sans-serif; /* Modern, clean font */
    color: #343a40; /* Dark grey for general text */
}
.stApp {
    background: linear-gradient(to right, #eaf2f8, #f8f9fa); /* Match body background */
}

/* Main Content Area Styling */
.st-emotion-cache-1avcm0k { /* Target the main content area */
    padding: 2.5rem 3rem; /* Increased padding */
    background-color: #ffffff; /* Pure white background for content blocks */
    border-radius: 15px; /* More rounded corners */
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.1); /* Softer, wider shadow */
    transition: all 0.3s ease-in-out; /* Smooth transition for hover effects */
    border: 1px solid #e0e0e0; /* Subtle border for definition */
}
.st-emotion-cache-1avcm0k:hover {
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15); /* Slightly more pronounced shadow on hover */
}

/* Header Styling */
h1, h2, h3 {
    color: #0056b3; /* Deeper, more professional blue for headers */
    text-align: center; /* Center align all headers */
    font-weight: 600; /* Medium-bold font */
    margin-bottom: 1.5rem; /* More space below headers */
    text-shadow: 1px 1px 3px rgba(0, 0, 0, 0.08); /* Finer text shadow */
}
h1 {
    font-size: 3em; /* Larger main title */
    padding-bottom: 0.5em; /* Padding below main title */
    border-bottom: 2px solid #007bff; /* Underline for main title */
}
h2 {
    font-size: 2.2em; /* Sub-headers */
    margin-top: 2rem; /* Space above sub-headers */
}
h3 {
    font-size: 1.8em;
}

/* Button Styling */
.stButton>button {
    background-color: #007bff; /* Primary blue for action buttons */
    color: white; /* White text on buttons */
    font-weight: bold; /* Bold text */
    padding: 0.8rem 1.8rem; /* Generous padding */
    border-radius: 8px; /* Rounded corners */
    border: none; /* No default border */
    transition: all 0.3s ease; /* Smooth hover transition */
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1); /* Button shadow */
    width: 100%; /* Full width for prediction button */
    margin-top: 1.5rem; /* Space above button */
}
.stButton>button:hover {
    background-color: #0056b3; /* Darker blue on hover */
    transform: translateY(-3px); /* Subtle lift effect */
    box-shadow: 0 6px 15px rgba(0, 0, 0, 0.2); /* Enhanced shadow on hover */
}

/* Input Widget Styling */
.stTextInput>div>div>input, .stSelectbox>div>div>select, .stSlider>div>div>div>div {
    border-radius: 8px; /* Rounded input fields */
    border: 1px solid #ced4da; /* Light grey border */
    padding: 0.75rem 1rem; /* Comfortable padding */
    box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.05); /* Inner shadow for depth */
}
.stSelectbox>div>div>select:focus, .stTextInput>div>div>input:focus {
    border-color: #80bdff; /* Blue border on focus */
    box-shadow: 0 0 0 0.2rem rgba(0, 123, 255, 0.25); /* Glow effect on focus */
    outline: none; /* Remove default outline */
}

/* Message Box Styling (Success/Warning) */
.stSuccess {
    background-color: #d4edda; /* Light green background */
    color: #155724; /* Dark green text */
    border-color: #c3e6cb; /* Green border */
    padding: 1.2rem; /* Increased padding */
    border-radius: 10px; /* Rounded corners */
    margin-bottom: 1.5rem; /* Space below messages */
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08); /* Soft shadow */
    font-size: 1.1em; /* Slightly larger font */
    text-align: center; /* Center align success message */
}
.stWarning {
    background-color: #fff3cd; /* Light yellow background */
    color: #856404; /* Dark yellow text */
    border-color: #ffeeba; /* Yellow border */
    padding: 1.2rem; /* Increased padding */
    border-radius: 10px; /* Rounded corners */
    margin-bottom: 1.5rem; /* Space below messages */
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08); /* Soft shadow */
    font-size: 1.1em; /* Slightly larger font */
    text-align: center; /* Center align warning message */
}

/* Spacing and Layout within columns */
.stVerticalBlock {
    gap: 1.8rem; /* Increased vertical space between elements */
}
.stHorizontalBlock {
    gap: 2rem; /* Increased horizontal space between columns */
}
/* Specific styling for column headers to ensure proper alignment */
.st-emotion-cache-1r6dm7m h2 { /* Targeting the h2 within columns for potential override */
    text-align: center; 
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# Define paths dynamically for robustness
current_dir = os.path.dirname(__file__) if '__file__' in locals() else os.getcwd()
model_path = os.path.join(current_dir, "linear_model.pkl")
data_path = os.path.join(current_dir, "Salary_Data.csv") # Path to the original dataset for encoders

# Load the trained machine learning model
try:
    model = joblib.load(model_path)
    st.success("Prediction model loaded successfully!")
except FileNotFoundError:
    st.error(f"Error: Model file not found at {model_path}. Please ensure 'linear_model.pkl' exists in the same directory as app.py.")
    st.stop() # Halt execution if model is missing
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Load the original dataset to maintain consistent Label Encoding mappings
try:
    original_data = pd.read_csv(data_path)
except FileNotFoundError:
    st.error(f"Error: Original data file not found at {data_path}. Please ensure 'Salary_Data.csv' exists.")
    st.stop()
except Exception as e:
    st.error(f"Error loading original data: {e}")
    st.stop()

# Pre-fit LabelEncoders using unique categories from the original dataset
# This ensures that encoding in the app matches the training encoding
gender_categories = original_data['Gender'].dropna().unique().tolist()
education_level_categories = original_data['Education Level'].dropna().unique().tolist()
job_title_categories = original_data['Job Title'].dropna().unique().tolist()

gender_encoder = LabelEncoder()
gender_encoder.fit(gender_categories)

education_level_encoder = LabelEncoder()
education_level_encoder.fit(education_level_categories)

job_title_encoder = LabelEncoder()
job_title_encoder.fit(job_title_categories)

# Streamlit Application Header
st.markdown("<h1 style='text-align: center;'>AI-Powered Salary Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size:1.2em;'>Input your professional details below to get an estimated salary.</p>", unsafe_allow_html=True)
st.markdown("---") # Visual separator

st.write("Please provide the following information:")

# Use columns for a well-aligned and organized input form
col1, col2 = st.columns(2)

with col1:
    st.markdown("<h2>Personal Information</h2>", unsafe_allow_html=True)
    age = st.slider("Age", min_value=18, max_value=65, value=30, help="Your current age.")
    gender_input = st.selectbox("Gender", options=gender_categories, help="Your biological sex.")

with col2:
    st.markdown("<h2>Professional Details</h2>", unsafe_allow_html=True)
    # Selectbox options use the pre-defined original categories
    education_level_input = st.selectbox("Education Level", options=education_level_categories, help="Your highest level of education.")
    job_title_input = st.selectbox("Job Title", options=job_title_categories, help="Your current job role.")
    years_of_experience = st.slider("Years of Experience", min_value=0.0, max_value=40.0, value=5.0, step=0.5, help="Total years of professional experience.")

# Create a Pandas DataFrame from user inputs
# Ensure column names match the features used during model training
input_data = pd.DataFrame([{
    'Age': age,
    'Gender': gender_input,
    'Education_Level': education_level_input, # Temporarily holds string value
    'Job Title': job_title_input,
    'Years_of_Experience': years_of_experience
}])

# Apply Label Encoding to categorical inputs using the pre-fitted encoders
input_data['Gender'] = gender_encoder.transform(input_data['Gender'])
input_data['Education_Level'] = education_level_encoder.transform(input_data['Education_Level'])
input_data['Job Title'] = job_title_encoder.transform(input_data['Job Title'])

# Ensure the final DataFrame for prediction has columns in the exact order as X_train
# This is crucial for models like Linear Regression
final_input_df = input_data[['Age', 'Gender', 'Education_Level', 'Job Title', 'Years_of_Experience']]

# Prediction Button
if st.button("Predict Salary"): # Button to trigger prediction
    try:
        prediction = model.predict(final_input_df)[0]
        st.success(f"### Estimated Salary: ${prediction:,.2f}") # Display formatted prediction
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}") # Error handling

st.markdown("""
<br><br>
<p style='text-align: center; font-size:0.9em; color:#6c757d;'>
    This prediction is based on a Linear Regression model trained on available data.
    Results are estimates and may vary.
</p>
""", unsafe_allow_html=True)
