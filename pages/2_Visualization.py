import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import load_heart_data, FEATURE_DESCRIPTIONS

df = load_heart_data()
sns.set_theme(style="whitegrid", palette="RdBu_r")
HEART_COLORS = ["#2ecc71", "#e74c3c"]

st.title("📊 Data Visualization")
st.markdown("Explore key patterns and clinical insights from the dataset.")

# ── 1. Target Distribution ───────────────────────────────────────────────
st.subheader("1. Disease Prevalence")
col1, col2 = st.columns([1, 2])

with col1:
    fig, ax = plt.subplots(figsize=(4, 4))
    counts = df['target'].value_counts()
    wedges, texts, autotexts = ax.pie(
        counts, labels=["No Disease", "Heart Disease"],
        autopct="%1.1f%%", colors=HEART_COLORS,
        startangle=90, wedgeprops=dict(width=0.6)
    )
    for t in autotexts:
        t.set_fontsize(13)
        t.set_fontweight("bold")
    ax.set_title("Patient Distribution", fontweight="bold")
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col2:
    st.markdown("""
    **Key insight:** The dataset is relatively balanced — **54.5%** of patients
    have heart disease and **45.5%** do not. This balance is ideal for training
    classification models without needing resampling techniques.

    A balanced dataset means our model learns both risk patterns equally well,
    avoiding bias toward predicting "no disease" by default.
    """)
    no_d = df[df.target==0]
    yes_d = df[df.target==1]
    comp = pd.DataFrame({
        "No Disease": [no_d.age.mean(), no_d.chol.mean(), no_d.thalach.mean(), no_d.trestbps.mean()],
        "Heart Disease": [yes_d.age.mean(), yes_d.chol.mean(), yes_d.thalach.mean(), yes_d.trestbps.mean()],
    }, index=["Avg Age", "Avg Cholesterol", "Avg Max HR", "Avg BP"])
    st.dataframe(comp.round(1), use_container_width=True)

st.markdown("---")

# ── 2. Age Distribution by Disease ───────────────────────────────────────
st.subheader("2. Age & Heart Disease")
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(6, 4))
    for val, label, color in zip([0,1], ["No Disease","Heart Disease"], HEART_COLORS):
        sns.kdeplot(df[df.target==val]['age'], ax=ax, label=label, color=color, fill=True, alpha=0.3)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Density")
    ax.set_title("Age Distribution by Diagnosis")
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(6, 4))
    age_bins = pd.cut(df['age'], bins=[29,40,50,60,70,80])
    disease_by_age = df.groupby(age_bins, observed=True)['target'].mean() * 100
    bars = ax.bar(
        [str(b) for b in disease_by_age.index],
        disease_by_age.values,
        color=["#e74c3c" if v > 50 else "#3498db" for v in disease_by_age.values]
    )
    ax.set_ylabel("% with Heart Disease")
    ax.set_xlabel("Age Group")
    ax.set_title("Disease Rate by Age Group")
    ax.set_ylim(0, 100)
    for bar, val in zip(bars, disease_by_age.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+1,
                f"{val:.0f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')
    st.pyplot(fig, use_container_width=True)
    plt.close()

st.info("📌 **Insight:** Risk increases sharply after age 50. Patients aged 60–70 show the highest disease rate, making age a critical predictor.")

st.markdown("---")

# ── 3. Chest Pain Type ────────────────────────────────────────────────────
st.subheader("3. Chest Pain Type vs. Diagnosis")
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(6, 4))
    cp_labels = {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-Anginal", 3: "Asymptomatic"}
    df['cp_label'] = df['cp'].map(cp_labels)
    ct = pd.crosstab(df['cp_label'], df['target'])
    ct.columns = ["No Disease", "Heart Disease"]
    ct.plot(kind='bar', ax=ax, color=HEART_COLORS, edgecolor='white', width=0.7)
    ax.set_xlabel("Chest Pain Type")
    ax.set_ylabel("Patient Count")
    ax.set_title("Chest Pain Type Distribution")
    ax.legend()
    plt.xticks(rotation=20, ha='right')
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col2:
    st.markdown("""
    **Chest pain types explained:**
    - **Typical Angina (0):** Classic heart-related chest pain — surprisingly fewer HD cases here
    - **Atypical Angina (1):** Less classic presentation, moderate HD association
    - **Non-Anginal (2):** Non-cardiac chest pain — moderate HD association
    - **Asymptomatic (3):** No chest pain — paradoxically highest HD rate 🚨

    📌 **Key insight:** Asymptomatic patients are most at risk, which is why
    routine screening matters — many high-risk patients *feel fine*.
    """)

st.markdown("---")

# ── 4. Correlation Heatmap ────────────────────────────────────────────────
st.subheader("4. Feature Correlation Matrix")
col1, col2 = st.columns([3, 1])

with col1:
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df[list(FEATURE_DESCRIPTIONS.keys()) + ['target']].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, linewidths=0.5, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col2:
    target_corr = df[list(FEATURE_DESCRIPTIONS.keys())].corrwith(df['target']).abs().sort_values(ascending=False)
    st.markdown("**Top correlations\nwith target:**")
    for feat, val in target_corr.head(7).items():
        direction = "🔴" if df[feat].corr(df['target']) > 0 else "🟢"
        st.write(f"{direction} **{feat}** — {val:.2f}")

st.markdown("---")

# ── 5. Key Clinical Features ──────────────────────────────────────────────
st.subheader("5. Key Clinical Features by Diagnosis")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Cholesterol
sns.boxplot(data=df, x='target', y='chol', palette=HEART_COLORS, ax=axes[0])
axes[0].set_xticklabels(["No Disease", "Heart Disease"])
axes[0].set_title("Cholesterol Levels")
axes[0].set_ylabel("mg/dl")

# Max Heart Rate
sns.boxplot(data=df, x='target', y='thalach', palette=HEART_COLORS, ax=axes[1])
axes[1].set_xticklabels(["No Disease", "Heart Disease"])
axes[1].set_title("Max Heart Rate")
axes[1].set_ylabel("bpm")

# ST Depression
sns.boxplot(data=df, x='target', y='oldpeak', palette=HEART_COLORS, ax=axes[2])
axes[2].set_xticklabels(["No Disease", "Heart Disease"])
axes[2].set_title("ST Depression (Oldpeak)")
axes[2].set_ylabel("mm")

plt.suptitle("Clinical Indicators by Diagnosis", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close()

st.success("""
📌 **Insights:**
- Heart disease patients tend to have **lower max heart rate** (thalach) — the heart can't reach high speeds
- **ST Depression** is significantly higher in disease patients — a key ECG marker
- Cholesterol differences are subtler but still meaningful
""")
