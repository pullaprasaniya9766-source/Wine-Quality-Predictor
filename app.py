import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("wine_model.pkl")

# Page config
st.set_page_config(
    page_title="Wine Quality Predictor",
    page_icon="🍷",
    layout="wide"
)

# Title
st.title("🍷 Wine Quality Prediction App")
st.write("Predict whether a wine is Good or Bad using Machine Learning")

# Accuracy Metric
st.metric("Model Accuracy", "82%")

# Tabs
tab1, tab2, tab3 = st.tabs([
    "Prediction",
    "About Project",
    "Feature Importance"
])

# ---------------- TAB 1 ----------------

# ---------------- TAB 1 ----------------

with tab1:

    st.header("Enter Wine Details")

    col1, col2 = st.columns(2)

    with col1:
        fixed_acidity = st.slider("Fixed Acidity", 4.0, 16.0, 8.0, 0.1)
        volatile_acidity = st.slider("Volatile Acidity", 0.1, 1.6, 0.5, 0.01)
        citric_acid = st.slider("Citric Acid", 0.0, 1.0, 0.3, 0.01)
        residual_sugar = st.slider("Residual Sugar", 0.5, 16.0, 2.5, 0.1)
        chlorides = st.slider("Chlorides", 0.01, 0.7, 0.08, 0.001)
        free_sulfur_dioxide = st.slider("Free Sulfur Dioxide", 1, 70, 15)

    with col2:
        total_sulfur_dioxide = st.slider("Total Sulfur Dioxide", 6, 300, 45)
        density = st.slider("Density", 0.9900, 1.0050, 0.9960, 0.0001)
        pH = st.slider("pH", 2.7, 4.1, 3.3, 0.01)
        sulphates = st.slider("Sulphates", 0.3, 2.0, 0.6, 0.01)
        alcohol = st.slider("Alcohol (%)", 8.0, 15.0, 10.0, 0.1)

    if st.button("Predict Wine Quality"):

        features = np.array([[
            fixed_acidity,
            volatile_acidity,
            citric_acid,
            residual_sugar,
            chlorides,
            free_sulfur_dioxide,
            total_sulfur_dioxide,
            density,
            pH,
            sulphates,
            alcohol
        ]])

        prediction = model.predict(features)

        if prediction[0] == 1:
            st.success("🍷 Good Quality Wine")
            st.balloons()
        else:
            st.error("❌ Bad Quality Wine")
# ---------------- TAB 2 ----------------

with tab2:

    st.header("Project Information")

    st.write("""
    This Machine Learning project predicts wine quality
    using physicochemical properties of wine.

    Algorithms Tested:
    - Logistic Regression
    - KNN
    - SVM
    - Naive Bayes
    - Random Forest

    Best Model:
    - Random Forest Classifier

    Accuracy Achieved:
    - 82%
    """)

# ---------------- TAB 3 ----------------

with tab3:

    st.header("Feature Importance")

    importance = {
        "alcohol": 0.198,
        "sulphates": 0.132,
        "total sulfur dioxide": 0.105,
        "volatile acidity": 0.099,
        "density": 0.082,
        "chlorides": 0.073,
        "pH": 0.069,
        "fixed acidity": 0.066,
        "citric acid": 0.062,
        "free sulfur dioxide": 0.060,
        "residual sugar": 0.054
    }

    st.bar_chart(importance)
        