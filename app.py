import streamlit as st
import numpy as np
import joblib
import os

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Autism Prediction System",
    page_icon="🧠",
    layout="wide"
)

# -----------------------------
# Custom CSS (Beautiful UI)
# -----------------------------
st.markdown("""
<style>

body {
    background-color: #f0f2f6;
}

.main-title {
    font-size:40px;
    font-weight:bold;
    text-align:center;
    color:#2c3e50;
}

.sub-text {
    text-align:center;
    font-size:18px;
    color:#555;
}

.stButton>button {
    background: linear-gradient(90deg, #4CAF50, #2ecc71);
    color:white;
    font-size:18px;
    border-radius:12px;
    height:3em;
    width:100%;
}

.card {
    padding:20px;
    border-radius:15px;
    background:white;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
    margin-bottom:20px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model & Scaler Safely
# -----------------------------
BASE_DIR = os.path.dirname(__file__)

model_path = os.path.join(BASE_DIR, "Project_model.pkl")
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.title("🧭 Navigation")

page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "🔍 Prediction", "📊 Model Information"]
)

# -----------------------------
# HOME PAGE
# -----------------------------
if page == "🏠 Home":

    st.markdown('<p class="main-title">🧠 Autism Prediction System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-text">Early Detection using Machine Learning</p>', unsafe_allow_html=True)

    st.image(
        "https://images.unsplash.com/photo-1588776814546-1ffcf47267a5",
        use_container_width=True
    )

    st.markdown("""
    <div class="card">
    <h3>📌 About Autism</h3>
    <p>
    Autism Spectrum Disorder (ASD) is a developmental condition that affects communication 
    and behavior. Early detection can significantly improve treatment outcomes.
    </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
    <h3>⚙ How This System Works</h3>
    <ul>
    <li>Uses Machine Learning algorithms</li>
    <li>Analyzes screening questionnaire</li>
    <li>Predicts autism risk instantly</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# -----------------------------
# PREDICTION PAGE
# -----------------------------
elif page == "🔍 Prediction":

    st.markdown('<p class="main-title">🔍 Autism Risk Prediction</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # Screening Questions
    A1 = col1.selectbox("A1 Score", [0,1])
    A2 = col2.selectbox("A2 Score", [0,1])
    A3 = col1.selectbox("A3 Score", [0,1])
    A4 = col2.selectbox("A4 Score", [0,1])
    A5 = col1.selectbox("A5 Score", [0,1])
    A6 = col2.selectbox("A6 Score", [0,1])
    A7 = col1.selectbox("A7 Score", [0,1])
    A8 = col2.selectbox("A8 Score", [0,1])
    A9 = col1.selectbox("A9 Score", [0,1])
    A10 = col2.selectbox("A10 Score", [0,1])

    gender = st.selectbox("Gender", ["Male", "Female"])
    result = st.number_input("Screening Score", min_value=0, max_value=10)

    # Encoding
    gender_val = 1 if gender == "Male" else 0

    # Input format (must match training features)
    input_data = np.array([
        A1,A2,A3,A4,A5,A6,A7,A8,A9,A10,
        gender_val,
        0,0,0,0,0,   # placeholders
        result,
        0,0
    ]).reshape(1,-1)

    input_scaled = scaler.transform(input_data)

    if st.button("🚀 Predict Autism"):

        prediction = model.predict(input_scaled)

        if prediction[0] == 1:
            st.markdown(
                "<h2 style='color:red; text-align:center;'>🚨 Autism Detected</h2>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                "<h2 style='color:green; text-align:center;'>✅ No Autism Detected</h2>",
                unsafe_allow_html=True
            )

# -----------------------------
# MODEL INFORMATION PAGE
# -----------------------------
elif page == "📊 Model Information":

    st.markdown('<p class="main-title">📊 Model Information</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
    <h3>📈 Models Used</h3>
    <ul>
    <li>Support Vector Machine (SVM)</li>
    <li>K-Nearest Neighbors (KNN)</li>
    <li>Decision Tree</li>
    <li>Random Forest (Final Model)</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
    <h3>🎯 Model Accuracy</h3>
    <ul>
    <li>SVM: ~95%</li>
    <li>KNN: ~93%</li>
    <li>Decision Tree: ~73%</li>
    <li>Random Forest: ~95%</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
    <h3>🧠 Conclusion</h3>
    <p>
    Random Forest provided the best balance between accuracy and generalization.
    The model avoids overfitting and performs well on unseen data.
    </p>
    </div>
    """, unsafe_allow_html=True)