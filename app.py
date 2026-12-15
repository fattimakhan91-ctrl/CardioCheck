
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="CardioCheck | Heart Health",
    page_icon="❤️",
    layout="wide"
)

# Load saved files
model = joblib.load("best_heart_model.pkl")
imputer = joblib.load("heart_imputer.pkl")
scaler = joblib.load("heart_scaler.pkl")

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #f3f7fb;
}
.main-title {
    color: #12304a;
    font-size: 42px;
    font-weight: 800;
}
.subtitle {
    color: #60758a;
    font-size: 17px;
}
.section-title {
    color: #12304a;
    font-size: 22px;
    font-weight: 700;
}
.result-card {
    background: white;
    padding: 25px;
    border-radius: 15px;
    border-left: 6px solid #159b91;
    margin-top: 20px;
}
div.stButton > button {
    background-color: #087e83;
    color: white;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: bold;
    width: 100%;
}
div.stButton > button:hover {
    background-color: #075e65;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">❤️ CardioCheck</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Heart Disease Risk Screening Assistant</div>',
    unsafe_allow_html=True
)

st.write("")
st.info(
    "Enter the 13 health-related features below "
    "to generate an educational model prediction."
)

# Sidebar
with st.sidebar:
    st.title("❤️ CardioCheck")
    st.write("Machine Learning Project")
    st.divider()
    st.subheader("About")
    st.write(
        "CardioCheck uses a trained Random Forest "
        "classification model for an educational "
        "heart disease prediction demonstration."
    )
    st.divider()
    st.caption("Model: Random Forest")
    st.caption("Dataset: Cleveland Heart Disease")

# Input sections
st.markdown(
    '<div class="section-title">👤 Personal Information</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 120, 45)

with col2:
    sex = st.selectbox(
        "Sex (0 = Female, 1 = Male)",
        [0, 1]
    )

st.divider()

st.markdown(
    '<div class="section-title">🩺 Medical Measurements</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    trestbps = st.number_input(
        "Resting Blood Pressure", 50, 250, 120
    )
    chol = st.number_input(
        "Serum Cholesterol", 50, 700, 200
    )

with col2:
    thalach = st.number_input(
        "Maximum Heart Rate", 50, 250, 150
    )
    oldpeak = st.number_input(
        "Oldpeak", -5.0, 10.0, 1.0, step=0.1
    )

with col3:
    fbs = st.selectbox("Fasting Blood Sugar", [0, 1])
    exang = st.selectbox(
        "Exercise Induced Angina", [0, 1]
    )

st.divider()

st.markdown(
    '<div class="section-title">📊 Clinical Features</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    cp = st.selectbox("Chest Pain Type", [1, 2, 3, 4])
    restecg = st.selectbox("Resting ECG", [0, 1, 2])

with col2:
    slope = st.selectbox("Slope", [1, 2, 3])
    ca = st.selectbox("Major Vessels (ca)", [0, 1, 2, 3])

with col3:
    thal = st.selectbox("Thal", [3, 6, 7])

# Prediction
st.write("")
st.divider()

if st.button("🔍 Generate Prediction"):

    input_data = pd.DataFrame([[
        age, sex, cp, trestbps, chol,
        fbs, restecg, thalach, exang,
        oldpeak, slope, ca, thal
    ]], columns=[
        'age', 'sex', 'cp', 'trestbps', 'chol',
        'fbs', 'restecg', 'thalach', 'exang',
        'oldpeak', 'slope', 'ca', 'thal'
    ])

    # Apply training preprocessing
    imputed_data = imputer.transform(input_data)
    scaled_data = scaler.transform(imputed_data)

    prediction = model.predict(scaled_data)[0]

    classes = list(model.classes_)
    disease_index = classes.index(1)
    probability = model.predict_proba(scaled_data)[0][disease_index]

    st.subheader("Prediction Results")

    if prediction == 1:
        st.warning("### High predicted risk category")
    else:
        st.success("### Low predicted risk category")

    st.metric(
        "Model-estimated probability for class 1",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "This percentage is the model's estimated probability, "
        "not a confirmed medical risk assessment."
    )

# Footer
st.divider()

st.markdown(
    "**CardioCheck | Machine Learning Project**"
)

st.warning(
    "Educational use only. This application is not a "
    "medical diagnostic tool. Its predictions must not "
    "be used to make healthcare decisions."
)
