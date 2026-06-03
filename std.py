import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide"
)

# ===============================
# 🌸 SOFT PASTEL BACKGROUND UI
# ===============================
st.markdown("""
<style>

/* PASTEL BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #a5f3fc, #fbcfe8, #ddd6fe);
    background-attachment: fixed;
}

/* TITLE */
.title {
    text-align: center;
    font-size: 45px;
    font-weight: 900;
    background: linear-gradient(90deg, #2563eb, #7c3aed, #db2777);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-top: 10px;
}

/* SUBTITLE */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #1f2937;
    margin-bottom: 20px;
}

/* GLASS INFO BOX */
.info-box {
    background: rgba(255,255,255,0.65);
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.12);
    text-align: center;
    backdrop-filter: blur(12px);
    font-weight: 600;
    color: #111827;
}

/* BUTTON */
.stButton>button {
    background: linear-gradient(90deg, #60a5fa, #a78bfa);
    color: white;
    width: 100%;
    font-size: 18px;
    border-radius: 12px;
    padding: 10px;
    border: none;
    font-weight: bold;
}

/* RESULT BOX */
.result {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
    margin-top: 20px;
    color: #111827;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background-color: #fdf2f8;
}

</style>
""", unsafe_allow_html=True)

# ===============================
# TITLE
# ===============================
st.markdown('<div class="title">🎓 Student Performance Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI Powered PASS / FAIL Prediction System</div>', unsafe_allow_html=True)

# ===============================
# INFO CARDS
# ===============================
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="info-box">📊 Machine Learning Model</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="info-box">🎯 Smart Prediction System</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="info-box">📚 Student Dataset Based</div>', unsafe_allow_html=True)

# ===============================
# DATA LOAD
# ===============================
df = pd.read_csv("student_performance.csv")

df.dropna(inplace=True)
df.columns = df.columns.str.strip()

df['Result'] = df['G3'].apply(lambda x: 1 if x >= 10 else 0)

X = df[['studytime', 'failures', 'absences', 'G1', 'G2']]
y = df['Result']

model = RandomForestClassifier()
model.fit(X, y)

# ===============================
# SIDEBAR INPUT
# ===============================
st.sidebar.header("📌 Enter Student Details")

studytime = st.sidebar.slider("Study Time (1-4)", 1, 4, 2)
failures = st.sidebar.slider("Failures", 0, 5, 0)
absences = st.sidebar.slider("Absences", 0, 50, 5)
G1 = st.sidebar.slider("G1 Marks", 0, 20, 10)
G2 = st.sidebar.slider("G2 Marks", 0, 20, 10)

# ===============================
# PREDICTION
# ===============================
if st.button("🚀 Predict Result", use_container_width=True):

    input_data = np.array([[studytime, failures, absences, G1, G2]])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.markdown("""
        <div class="result" style="background:#bff0d4;">
        🎉 STUDENT WILL PASS
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result" style="background:#ffd6e8;">
        ❌ STUDENT WILL FAIL
        </div>
        """, unsafe_allow_html=True)