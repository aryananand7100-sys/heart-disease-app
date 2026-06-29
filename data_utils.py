import pandas as pd
import numpy as np
import streamlit as st

@st.cache_data
def load_heart_data():
    """
    Realistic synthetic Heart Disease dataset modelled after UCI Cleveland.
    303 patients, 13 clinical features, binary target (0=no disease, 1=disease).
    Features are correlated with the target to match real clinical patterns.
    """
    np.random.seed(42)
    n = 303
    has_disease = np.random.binomial(1, 0.5, n)

    age      = np.where(has_disease, np.random.normal(56,9,n), np.random.normal(52,9,n)).clip(29,77).astype(int)
    sex      = np.random.binomial(1, 0.68, n)
    cp       = np.where(has_disease,
                    np.random.choice([0,1,2,3], n, p=[0.15,0.20,0.25,0.40]),
                    np.random.choice([0,1,2,3], n, p=[0.40,0.25,0.20,0.15]))
    trestbps = np.where(has_disease, np.random.normal(135,20,n), np.random.normal(128,18,n)).clip(94,200).astype(int)
    chol     = np.where(has_disease, np.random.normal(255,50,n), np.random.normal(242,50,n)).clip(126,564).astype(int)
    fbs      = np.random.binomial(1, 0.15, n)
    restecg  = np.where(has_disease,
                    np.random.choice([0,1,2], n, p=[0.40,0.40,0.20]),
                    np.random.choice([0,1,2], n, p=[0.55,0.35,0.10]))
    thalach  = np.where(has_disease, np.random.normal(140,23,n), np.random.normal(158,20,n)).clip(71,202).astype(int)
    exang    = np.where(has_disease, np.random.binomial(1,0.55,n), np.random.binomial(1,0.15,n))
    oldpeak  = np.where(has_disease, np.random.exponential(1.8,n), np.random.exponential(0.6,n)).clip(0,6.2).round(1)
    slope    = np.where(has_disease,
                    np.random.choice([0,1,2], n, p=[0.10,0.55,0.35]),
                    np.random.choice([0,1,2], n, p=[0.20,0.35,0.45]))
    ca       = np.where(has_disease,
                    np.random.choice([0,1,2,3], n, p=[0.30,0.30,0.20,0.20]),
                    np.random.choice([0,1,2,3], n, p=[0.55,0.25,0.12,0.08])).astype(int)
    thal     = np.where(has_disease,
                    np.random.choice([3,6,7], n, p=[0.18,0.15,0.67]),
                    np.random.choice([3,6,7], n, p=[0.73,0.12,0.15])).astype(float)

    df = pd.DataFrame({
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
        'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach,
        'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca,
        'thal': thal, 'target': has_disease
    })

    # Continuous risk score (0-100) with noise for realistic regression
    base_score = (
        0.20 * (df["age"] - 29) / 48 * 100 +
        0.10 * df["sex"] * 100 +
        0.15 * df["cp"] / 3 * 100 +
        0.10 * (df["trestbps"] - 94) / 106 * 100 +
        0.10 * df["exang"] * 100 +
        0.15 * df["oldpeak"] / 6.2 * 100 +
        0.10 * (1 - df["thalach"] / 202) * 100 +
        0.10 * df["ca"] / 3 * 100
    )
    noise = np.random.normal(0, 8, n)
    df["risk_score"] = (base_score + noise).clip(0, 100).round(1)

    return df


FEATURE_DESCRIPTIONS = {
    "age":      "Age (years)",
    "sex":      "Sex (1=Male, 0=Female)",
    "cp":       "Chest Pain Type (0–3)",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol":     "Serum Cholesterol (mg/dl)",
    "fbs":      "Fasting Blood Sugar > 120 mg/dl",
    "restecg":  "Resting ECG Results (0–2)",
    "thalach":  "Max Heart Rate Achieved",
    "exang":    "Exercise-Induced Angina (1=Yes)",
    "oldpeak":  "ST Depression (Exercise vs Rest)",
    "slope":    "Slope of Peak Exercise ST Segment",
    "ca":       "No. of Major Vessels Colored (0–3)",
    "thal":     "Thalassemia (3=Normal, 6=Fixed, 7=Reversible)",
}

FEATURES = list(FEATURE_DESCRIPTIONS.keys())
