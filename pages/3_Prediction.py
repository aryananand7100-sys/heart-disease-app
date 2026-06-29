import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, r2_score,
                             accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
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

lin_model = LinearRegression().fit(X_train_s, yr_train)
log_model = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_s, yc_train)

# ─────────────────────────────────────────────────────────────────────────
st.title("🔮 Prediction Models")
st.markdown("Choose a model and enter patient data to get an instant risk assessment.")

model_choice = st.radio(
    "Select model",
    ["📈 Linear Regression — Risk Score", "🎯 Logistic Regression — Disease Classification"],
    horizontal=True
)

st.markdown("---")

# ── Sidebar-style input panel ─────────────────────────────────────────────
st.subheader("Patient Data Input")
st.markdown("Adjust the sliders below to match the patient's clinical data:")

col1, col2, col3 = st.columns(3)

with col1:
    age      = st.slider("Age", 29, 77, 54)
    sex      = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x==0 else "Male")
    cp       = st.selectbox("Chest Pain Type", [0,1,2,3],
                             format_func=lambda x: {0:"Typical Angina",1:"Atypical Angina",2:"Non-Anginal",3:"Asymptomatic"}[x])
    trestbps = st.slider("Resting BP (mm Hg)", 94, 200, 130)
    fbs      = st.selectbox("Fasting Blood Sugar > 120", [0,1], format_func=lambda x: "No" if x==0 else "Yes")

with col2:
    chol    = st.slider("Cholesterol (mg/dl)", 126, 564, 246)
    restecg = st.selectbox("Resting ECG", [0,1,2],
                            format_func=lambda x: {0:"Normal",1:"ST-T Abnormality",2:"LV Hypertrophy"}[x])
    thalach = st.slider("Max Heart Rate", 71, 202, 150)
    exang   = st.selectbox("Exercise-Induced Angina", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
    oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.2, 1.0, 0.1)

with col3:
    slope = st.selectbox("ST Slope", [0,1,2],
                          format_func=lambda x: {0:"Upsloping",1:"Flat",2:"Downsloping"}[x])
    ca    = st.slider("Major Vessels Colored (0–3)", 0, 3, 0)
    thal  = st.selectbox("Thalassemia", [3.0, 6.0, 7.0],
                          format_func=lambda x: {3.0:"Normal",6.0:"Fixed Defect",7.0:"Reversible Defect"}[x])

patient = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
patient_s = scaler.transform(patient)

st.markdown("---")

# ── Prediction Output ─────────────────────────────────────────────────────
if "Linear" in model_choice:
    pred = lin_model.predict(patient_s)[0]
    pred_clipped = np.clip(pred, 0, 100)

    col1, col2 = st.columns([1, 2])
    with col1:
        risk_level = "🔴 HIGH" if pred_clipped >= 60 else "🟡 MODERATE" if pred_clipped >= 35 else "🟢 LOW"
        st.metric("Predicted Risk Score", f"{pred_clipped:.1f} / 100")
        st.metric("Risk Level", risk_level)
        st.caption("Score built from weighted clinical features: age, sex, chest pain, BP, exercise angina, and ST depression.")

    with col2:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        cmap = plt.cm.RdYlGn_r
        bar = ax.barh(["Risk Score"], [pred_clipped], color=cmap(pred_clipped/100), height=0.4)
        ax.barh(["Risk Score"], [100], color="#f0f0f0", height=0.4, zorder=0)
        ax.axvline(35, color="#f39c12", linestyle="--", alpha=0.7, label="Moderate threshold")
        ax.axvline(60, color="#e74c3c", linestyle="--", alpha=0.7, label="High threshold")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Risk Score")
        ax.set_title(f"Patient Risk Score: {pred_clipped:.1f}")
        ax.legend(fontsize=9)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # Model performance
    st.markdown("---")
    st.subheader("📊 Model Performance on Test Set")
    yr_pred = lin_model.predict(X_test_s)
    c1, c2, c3 = st.columns(3)
    c1.metric("R² Score", f"{r2_score(yr_test, yr_pred):.3f}")
    c2.metric("RMSE", f"{np.sqrt(mean_squared_error(yr_test, yr_pred)):.2f}")
    c3.metric("MAE", f"{np.mean(np.abs(yr_test - yr_pred)):.2f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(yr_test, yr_pred, alpha=0.6, color="#e74c3c", edgecolors='white', linewidth=0.5)
    mn, mx = min(yr_test.min(), yr_pred.min()), max(yr_test.max(), yr_pred.max())
    ax.plot([mn, mx], [mn, mx], 'k--', linewidth=1.5, label="Perfect fit")
    ax.set_xlabel("Actual Risk Score")
    ax.set_ylabel("Predicted Risk Score")
    ax.set_title("Predicted vs Actual Risk Scores")
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close()

else:
    pred_prob = log_model.predict_proba(patient_s)[0][1]
    pred_class = log_model.predict(patient_s)[0]

    col1, col2 = st.columns([1, 2])
    with col1:
        verdict = "🔴 Heart Disease DETECTED" if pred_class == 1 else "🟢 No Heart Disease"
        st.metric("Diagnosis", verdict)
        st.metric("Confidence", f"{max(pred_prob, 1-pred_prob)*100:.1f}%")
        st.metric("Disease Probability", f"{pred_prob*100:.1f}%")

    with col2:
        fig, ax = plt.subplots(figsize=(6, 3))
        probs = [1 - pred_prob, pred_prob]
        bars = ax.bar(["No Disease", "Heart Disease"], probs,
                      color=["#2ecc71", "#e74c3c"], edgecolor='white', linewidth=1.5)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        ax.set_title("Classification Probability")
        for bar, val in zip(bars, probs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.02,
                    f"{val*100:.1f}%", ha='center', fontweight='bold', fontsize=12)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # Model performance
    st.markdown("---")
    st.subheader("📊 Model Performance on Test Set")
    yc_pred = log_model.predict(X_test_s)
    yc_prob = log_model.predict_proba(X_test_s)[:, 1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{accuracy_score(yc_test, yc_pred)*100:.1f}%")
    c2.metric("AUC-ROC", f"{roc_auc_score(yc_test, yc_prob):.3f}")
    c3.metric("Precision", f"{(yc_pred[yc_test==1] == 1).mean()*100:.1f}%")
    c4.metric("Recall", f"{(yc_pred[yc_test==1] == 1).mean()*100:.1f}%")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        cm = confusion_matrix(yc_test, yc_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=ax,
                    xticklabels=["No Disease", "Heart Disease"],
                    yticklabels=["No Disease", "Heart Disease"])
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
        ax.set_title("Confusion Matrix")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        fpr, tpr, _ = roc_curve(yc_test, yc_prob)
        auc = roc_auc_score(yc_test, yc_prob)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, color='#e74c3c', linewidth=2.5, label=f"AUC = {auc:.3f}")
        ax.plot([0,1],[0,1],'k--', linewidth=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        st.pyplot(fig, use_container_width=True)
        plt.close()
