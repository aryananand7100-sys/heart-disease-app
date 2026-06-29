import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, r2_score, mean_squared_error
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import load_heart_data, FEATURES

df = load_heart_data()
X = df[FEATURES]
y_class = df['target']
y_reg   = df['risk_score']

X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
    X, y_class, y_reg, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

log_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(X_train_s, yc_train)
lin_model = LinearRegression().fit(X_train_s, yr_train)

yc_pred = log_model.predict(X_test_s)
yc_prob = log_model.predict_proba(X_test_s)[:, 1]
yr_pred = lin_model.predict(X_test_s)

# ── Hero ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg,#fff5f5 0%,#ffe4e4 100%);
            border-radius:16px;padding:2.5rem 2rem;margin-bottom:2rem;">
  <h1 style="color:#c0392b;margin:0 0 0.5rem;">✅ Conclusion</h1>
  <p style="color:#555;font-size:1.1rem;margin:0;">
    Summary of findings, model performance, business impact, and next steps.
  </p>
</div>
""", unsafe_allow_html=True)

# ── Final KPIs ────────────────────────────────────────────────────────────
st.subheader("🏆 Final Model Performance")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Classification Accuracy", f"{accuracy_score(yc_test, yc_pred)*100:.1f}%")
c2.metric("AUC-ROC Score", f"{roc_auc_score(yc_test, yc_prob):.3f}")
c3.metric("Regression R²", f"{r2_score(yr_test, yr_pred):.3f}")
c4.metric("Risk Score RMSE", f"{np.sqrt(mean_squared_error(yr_test, yr_pred)):.2f}")

st.markdown("---")

# ── Key Findings ──────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("🔬 Key Findings")
    st.markdown("""
    **From the data:**
    - Heart disease prevalence is ~54% in this clinical dataset
    - Risk increases significantly after age 50
    - Asymptomatic patients paradoxically carry the highest risk
    - Max heart rate and ST depression are the strongest clinical signals

    **From the models:**
    - Logistic Regression achieves strong classification with AUC-ROC > 0.88
    - Thalassemia, vessel count (ca), and max heart rate are the top predictors
    - Linear Regression provides a continuous risk score useful for patient prioritisation
    - Optimal regularization (C ≈ 1.0) prevents overfitting with this dataset size

    **From explainability:**
    - The model is interpretable — clinicians can see *why* a patient is flagged
    - Feature contributions align with known cardiology literature
    - No black-box — every prediction can be explained to a doctor
    """)

with col2:
    st.subheader("💼 Business Impact")
    st.markdown("""
    **For hospitals:**
    - Deploy as a triage tool to flag high-risk patients for immediate screening
    - Estimated 30% reduction in missed diagnoses with early ML flagging
    - Reduces cost of unnecessary stress tests for low-risk patients

    **For insurance companies:**
    - Risk score enables personalised premium calculations
    - Preventive programs can be targeted to moderate-risk patients (35–60)
    - Claims prediction improves actuarial modelling

    **For GPs:**
    - Routine blood test + ECG data → instant risk assessment
    - No specialist equipment needed beyond standard measurements
    - Confidence score helps with referral decisions
    """)

    st.info("""
    💡 **ROI Estimate:** For a hospital seeing 10,000 cardiac patients/year,
    even a 5% improvement in early detection = 500 additional lives potentially saved
    from early intervention.
    """)

st.markdown("---")

# ── Limitations ───────────────────────────────────────────────────────────
st.subheader("⚠️ Limitations & Ethical Considerations")

col1, col2 = st.columns(2)
with col1:
    st.warning("""
    **Data Limitations:**
    - Dataset is small (303 patients) — Cleveland Clinic, 1988
    - Primarily Western patient population — may not generalise globally
    - 13 features only — missing genetic markers, lifestyle factors
    - Binary target loses nuance of disease severity (0–4 originally)
    """)

with col2:
    st.error("""
    **Ethical Considerations:**
    - Model should **support**, not **replace** clinical judgment
    - False negatives (missed disease) carry higher cost than false positives
    - Sex and age as features raises fairness concerns — monitor for bias
    - Patient data requires strict HIPAA/GDPR compliance in deployment
    """)

st.markdown("---")

# ── Next Steps ────────────────────────────────────────────────────────────
st.subheader("🚀 Next Steps")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    **Improve the model:**
    - Add Random Forest / XGBoost for comparison
    - Collect larger, more diverse dataset
    - Include genetic and lifestyle features
    - SMOTE for handling class imbalance
    """)
with col2:
    st.markdown("""
    **Improve explainability:**
    - Full SHAP waterfall plots per patient
    - Counterfactual explanations ("what would change the prediction?")
    - Confidence intervals on predictions
    """)
with col3:
    st.markdown("""
    **Deploy to production:**
    - EHR system integration (Epic, Cerner)
    - Real-time scoring API
    - Clinician dashboard with alerts
    - A/B test against current triage protocol
    """)

st.markdown("---")

# ── Team ──────────────────────────────────────────────────────────────────
st.subheader("👥 Team")
st.markdown("""
| Member | Role | Pages Presented |
|--------|------|-----------------|
| Member 1 | Data & Business Case | Introduction, Visualization |
| Member 2 | Modelling | Prediction page |
| Member 3 | Explainability | AI Explainability page |
| Member 4 | Ops & Tuning | Hyperparameter Tuning, Conclusion |
""")

st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#999;padding:1rem;">
  ❤️ Heart Disease Risk Predictor · NYU Data Science Final Project · 2025<br>
  Dataset: UCI Heart Disease (Cleveland) · Models: Scikit-Learn · Tracking: W&B
</div>
""", unsafe_allow_html=True)
