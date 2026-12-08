
import streamlit as st
import numpy as np

from src.pipeline.predict_pipeline import CustomData, PredictPipeline


# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("Student Performance Prediction")

st.write("Enter the student details below to predict the maths score.")

# Creating input form
with st.form("student_prediction_form"):

    st.subheader("Student Information")

    gender = st.selectbox(
        "Gender",
        ["male", "female"]
    )

    race_ethnicity = st.selectbox(
        "Race/Ethnicity",
        ["group A", "group B", "group C", "group D", "group E"]
    )

    parental_level_of_education = st.selectbox(
        "Parental Level of Education",
        [
            "associate's degree",
            "bachelor's degree",
            "high school",
            "master's degree",
            "some college",
            "some high school"
        ]
    )

    lunch = st.selectbox(
        "Lunch",
        ["standard", "free/reduced"]
    )

    test_preparation_course = st.selectbox(
        "Test Preparation Course",
        ["none", "completed"]
    )

    reading_score = st.number_input(
        "Reading Score",
        min_value=0,
        max_value=100,
        value=50
    )

    writing_score = st.number_input(
        "Writing Score",
        min_value=0,
        max_value=100,
        value=50
    )

    submit = st.form_submit_button("Predict Maths Score")

    
if submit:
    try:
        data = CustomData(
            gender=gender,
            race_ethnicity=race_ethnicity,
            parental_level_of_education=parental_level_of_education,
            lunch=lunch,
            test_preparation_course=test_preparation_course,
            reading_score=reading_score,
            writing_score=writing_score
        )

        pred_df = data.get_data_as_data_frame()

        predict_pipeline = PredictPipeline()

        results = predict_pipeline.predict(pred_df)

        st.success("Prediction completed successfully!")

        st.subheader("Predicted Maths Score")

        st.metric(
            label="Maths Score",
            value=f"{float(results[0]):.2f}"
        )

    except Exception as e:
        st.error(f"Error occurred: {e}")

