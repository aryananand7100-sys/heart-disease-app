import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import load_heart_data, FEATURES, FEATURE_DESCRIPTIONS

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

log_model = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_s, yc_train)
lin_model = LinearRegression().fit(X_train_s, yr_train)

st.title("🧠 AI Explainability")
st.markdown("""
Understanding *why* the model makes a prediction is as important as the prediction itself.
This page breaks down feature importance and individual patient explanations.
""")

tab1, tab2, tab3 = st.tabs(["📊 Global Feature Importance", "🔍 Coefficient Analysis", "👤 Patient-Level Explanation"])

# ── Tab 1: Global Feature Importance ─────────────────────────────────────
with tab1:
    st.subheader("Which features matter most?")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Logistic Regression — Classification Model**")
        coefs = pd.Series(np.abs(log_model.coef_[0]), index=FEATURES).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        colors = ["#e74c3c" if v > coefs.median() else "#3498db" for v in coefs.values]
        bars = ax.barh(coefs.index, coefs.values, color=colors, edgecolor='white')
        ax.set_xlabel("Absolute Coefficient (Importance)")
        ax.set_title("Feature Importance\n(Logistic Regression)")
        ax.set_yticklabels([FEATURE_DESCRIPTIONS.get(f, f).split('(')[0].strip() for f in coefs.index])
        red_patch = mpatches.Patch(color='#e74c3c', label='Above median importance')
        blue_patch = mpatches.Patch(color='#3498db', label='Below median importance')
        ax.legend(handles=[red_patch, blue_patch], fontsize=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        st.markdown("**Linear Regression — Risk Score Model**")
        lin_coefs = pd.Series(np.abs(lin_model.coef_), index=FEATURES).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        colors2 = ["#e74c3c" if v > lin_coefs.median() else "#3498db" for v in lin_coefs.values]
        ax.barh(lin_coefs.index, lin_coefs.values, color=colors2, edgecolor='white')
        ax.set_xlabel("Absolute Coefficient (Importance)")
        ax.set_title("Feature Importance\n(Linear Regression)")
        ax.set_yticklabels([FEATURE_DESCRIPTIONS.get(f, f).split('(')[0].strip() for f in lin_coefs.index])
        ax.legend(handles=[red_patch, blue_patch], fontsize=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.info("""
    📌 **Key Findings:**
    - **Thalassemia (thal)** and **number of vessels colored (ca)** are the strongest predictors in both models
    - **Max heart rate (thalach)** and **exercise-induced angina (exang)** are crucial clinical signals
    - **ST depression (oldpeak)** is a key ECG-based predictor
    - Age and sex, while important clinically, rank lower here because other features capture more direct cardiac signals
    """)

# ── Tab 2: Coefficient Direction Analysis ────────────────────────────────
with tab2:
    st.subheader("Coefficient Direction — What increases risk?")
    st.markdown("Positive coefficients increase predicted risk. Negative ones reduce it.")

    log_coef_raw = pd.Series(log_model.coef_[0], index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in log_coef_raw.values]
    bars = ax.barh(log_coef_raw.index, log_coef_raw.values, color=colors, edgecolor='white', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=1.2)
    ax.set_xlabel("Coefficient Value")
    ax.set_title("Logistic Regression Coefficients — Direction of Effect on Heart Disease Risk")
    ax.set_yticklabels([FEATURE_DESCRIPTIONS.get(f, f) for f in log_coef_raw.index], fontsize=9)

    red_patch = mpatches.Patch(color='#e74c3c', label='Increases risk →')
    green_patch = mpatches.Patch(color='#2ecc71', label='← Decreases risk')
    ax.legend(handles=[red_patch, green_patch])
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🔴 Risk-increasing features")
        pos = log_coef_raw[log_coef_raw > 0].sort_values(ascending=False)
        for feat, val in pos.items():
            st.write(f"**{FEATURE_DESCRIPTIONS.get(feat, feat)}** → +{val:.3f}")

    with col2:
        st.markdown("#### 🟢 Risk-reducing features")
        neg = log_coef_raw[log_coef_raw < 0].sort_values()
        for feat, val in neg.items():
            st.write(f"**{FEATURE_DESCRIPTIONS.get(feat, feat)}** → {val:.3f}")

# ── Tab 3: Patient-Level Explanation ─────────────────────────────────────
with tab3:
    st.subheader("Individual Patient Explanation")
    st.markdown("Select a patient from the test set to see which features drove their prediction.")

    patient_idx = st.slider("Select patient index", 0, len(X_test)-1, 0)
    patient_row = X_test.iloc[patient_idx]
    patient_s = scaler.transform(patient_row.values.reshape(1, -1))

    pred_prob = log_model.predict_proba(patient_s)[0][1]
    pred_class = log_model.predict(patient_s)[0]
    actual = yc_test.iloc[patient_idx]

    c1, c2, c3 = st.columns(3)
    c1.metric("Actual Diagnosis", "Heart Disease ❤️‍🔥" if actual==1 else "No Disease ✅")
    c2.metric("Model Prediction", "Heart Disease ❤️‍🔥" if pred_class==1 else "No Disease ✅")
    c3.metric("Disease Probability", f"{pred_prob*100:.1f}%")

    if pred_class == actual:
        st.success("✅ Model predicted correctly for this patient!")
    else:
        st.error("❌ Model was incorrect for this patient — see which features misled it below.")

    # Feature contribution waterfall
    st.markdown("#### Feature contributions to this prediction")
    contributions = patient_s[0] * log_model.coef_[0]
    contrib_df = pd.DataFrame({
        "Feature": [FEATURE_DESCRIPTIONS.get(f, f) for f in FEATURES],
        "Value": patient_row.values,
        "Contribution": contributions
    }).sort_values("Contribution", key=abs, ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#e74c3c" if c > 0 else "#2ecc71" for c in contrib_df["Contribution"]]
    ax.barh(contrib_df["Feature"], contrib_df["Contribution"], color=colors, edgecolor='white')
    ax.axvline(0, color='black', linewidth=1)
    ax.set_xlabel("Contribution to Prediction (positive = increases risk)")
    ax.set_title(f"Feature Contributions — Patient #{patient_idx}")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("#### Patient's clinical values")
    val_df = pd.DataFrame({
        "Feature": FEATURES,
        "Description": [FEATURE_DESCRIPTIONS.get(f, f) for f in FEATURES],
        "Value": patient_row.values.round(2)
    })
    st.dataframe(val_df, use_container_width=True, hide_index=True)
