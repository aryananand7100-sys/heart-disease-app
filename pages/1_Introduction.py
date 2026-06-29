import streamlit as st
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import load_heart_data, FEATURE_DESCRIPTIONS

df = load_heart_data()

# ── Hero ────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg,#fff5f5 0%,#ffe4e4 100%);
            border-radius:16px;padding:2.5rem 2rem;margin-bottom:2rem;">
  <h1 style="color:#c0392b;margin:0 0 0.5rem;font-size:2.4rem;">❤️ Heart Disease Risk Predictor</h1>
  <p style="color:#555;font-size:1.1rem;margin:0;max-width:680px;">
    Cardiovascular disease is the <strong>#1 cause of death globally</strong>,
    claiming 17.9 million lives each year. Early prediction saves lives.
    This app uses machine learning to identify high-risk patients before
    symptoms become critical.
  </p>
</div>
""", unsafe_allow_html=True)

# ── KPI Row ─────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Dataset Size", f"{len(df)} patients")
with c2:
    st.metric("Features", "13 clinical")
with c3:
    pct = round(df['target'].mean()*100, 1)
    st.metric("Disease Rate", f"{pct}%")
with c4:
    st.metric("Data Source", "UCI Cleveland")

st.markdown("---")

# ── Business Case ────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("🏥 The Business Problem")
    st.markdown("""
    Hospitals and insurance companies face a critical challenge:
    **identifying patients at high risk of heart disease early enough to intervene.**

    - Traditional diagnosis relies on expensive stress tests and imaging
    - Many patients are only identified *after* a cardiac event
    - A predictive model using routine clinical data can **flag high-risk patients immediately**

    **Who benefits?**
    - 🏥 **Hospitals** — prioritize high-risk patients for early screening
    - 💊 **Insurance providers** — personalise premiums and preventive programs
    - 🧑‍⚕️ **General practitioners** — make faster, data-backed referrals
    - 👤 **Patients** — earlier diagnosis, better outcomes
    """)

with col2:
    st.subheader("🎯 What We Predict")
    st.info("""
    **Primary target:** Presence of heart disease (Yes / No)

    **Secondary target:** Continuous risk score (0–100) built from clinical features — useful for ranking patients by urgency.

    **Two models compared:**
    - Linear Regression (risk score)
    - Logistic Regression (classification)
    """)

st.markdown("---")

# ── Dataset Overview ─────────────────────────────────────────────────────
st.subheader("📋 Dataset Overview — UCI Heart Disease (Cleveland)")
st.markdown("""
The **UCI Heart Disease Dataset** is one of the most studied medical datasets in ML.
Collected at the Cleveland Clinic Foundation, it contains 303 patient records
with 13 clinical and demographic features.
""")

tab1, tab2 = st.tabs(["📄 Raw Data Sample", "📖 Feature Glossary"])

with tab1:
    st.dataframe(df.head(20), use_container_width=True)

with tab2:
    rows = []
    for feat, desc in FEATURE_DESCRIPTIONS.items():
        rows.append({
            "Feature": feat,
            "Description": desc,
            "Type": "Continuous" if feat in ["age","trestbps","chol","thalach","oldpeak"] else "Categorical",
            "Range": f"{df[feat].min():.0f} – {df[feat].max():.0f}"
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.markdown("---")
st.subheader("📊 Quick Stats")
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("**Age distribution**")
    st.write(df['age'].describe().round(1).to_frame().T)
with c2:
    st.markdown("**Cholesterol**")
    st.write(df['chol'].describe().round(1).to_frame().T)
with c3:
    st.markdown("**Max Heart Rate**")
    st.write(df['thalach'].describe().round(1).to_frame().T)
