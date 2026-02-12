import streamlit as st
import joblib
import numpy as np
import pandas as pd

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="AI Exam Score Predictor",
    page_icon="🎓",
    layout="wide"
)

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>

/* ===== Background ===== */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

/* ===== Force all text white ===== */
html, body, [class*="css"] {
    color: white !important;
}

/* ===== Main Title ===== */
h1 {
    text-align: center;
    font-size: 60px !important;
    font-weight: 800;
    color: white !important;
    margin-bottom: 5px;
}

/* ===== Subtitle ===== */
.subtitle {
    text-align: center;
    color: rgba(255,255,255,0.85);
    font-size: 22px;
    font-weight: 300;
    letter-spacing: 2px;
    margin-bottom: 40px;
}

/* ===== Section Headers ===== */
h2, h3 {
    color: white !important;
}

/* ===== Slider Label ===== */
div[data-baseweb="slider"] label {
    color: white !important;
    font-size: 22px !important;
    font-weight: 700 !important;
}

/* ===== Slider Numbers ===== */
div[data-baseweb="slider"] span {
    color: white !important;
}

/* ===== Button ===== */
.stButton>button {
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    color: white;
    font-size: 22px;
    font-weight: bold;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    border: none;
    transition: 0.3s ease;
}

.stButton>button:hover {
    transform: scale(1.03);
    background: linear-gradient(90deg, #0072ff, #00c6ff);
}

/* ===== Result Box ===== */
.result-box {
    background: rgba(255, 255, 255, 0.1);
    padding: 35px;
    border-radius: 20px;
    text-align: center;
    font-size: 30px;
    font-weight: bold;
    color: white;
    box-shadow: 0 0 25px rgba(0, 198, 255, 0.5);
    margin-top: 20px;
}

/* ===== Fix Slider Label Color ===== */
div[data-baseweb="slider"] > div {
    color: white !important;
}

div[data-baseweb="slider"] label {
    color: white !important;
    font-size: 22px !important;
    font-weight: 700 !important;
}

/* ตัวเลขค่าปัจจุบัน */
div[data-baseweb="slider"] span {
    color: white !important;
}

/* ข้อความด้านซ้ายทั้งหมด */
section[data-testid="stSidebar"] {
    color: white !important;
}

/* Force all text inside main container */
[data-testid="stAppViewContainer"] * {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

# -------------------- LOAD MODEL --------------------
model = joblib.load("exam_score_model.pkl")

# -------------------- HEADER --------------------
st.markdown("<h1>🎓 AI Exam Score Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Multiple Linear Regression Model Deployment</p>", unsafe_allow_html=True)
st.markdown("---")

# -------------------- LAYOUT --------------------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📊 Input Student Data")

    hours_study = st.slider("Hours of Study", 0, 15, 5)
    attendance = st.slider("Attendance (%)", 0, 100, 75)
    assignment_score = st.slider("Assignment Score", 0, 100, 70)
    sleep_hours = st.slider("Sleep Hours", 0, 12, 7)

    predict_button = st.button("🚀 Predict Exam Score")

with col2:
    st.subheader("📈 Model Insight")

    st.info("""
    This model predicts exam score based on:
    - Study hours
    - Class attendance
    - Assignment performance
    - Sleep duration
    
    Model Type: Multiple Linear Regression
    """)

# -------------------- PREDICTION --------------------
if predict_button:
    input_data = np.array([[hours_study, attendance, assignment_score, sleep_hours]])
    prediction = model.predict(input_data)[0]

    st.markdown("---")

    st.markdown(
        f"<div class='result-box'>🎯 Predicted Exam Score: {prediction:.2f}</div>",
        unsafe_allow_html=True
    )

    # Performance interpretation
    if prediction >= 80:
        st.success("Excellent performance expected! 🌟")
    elif prediction >= 60:
        st.warning("Moderate performance. Can improve further.")
    else:
        st.error("Low predicted score. Needs significant improvement.")
