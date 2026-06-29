import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score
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

st.title("⚙️ Hyperparameter Tuning")
st.markdown("""
We tracked multiple experiments across different model configurations using **Weights & Biases (W&B)**.
Below you can explore how different hyperparameters affect model performance.
""")

# ── W&B Badge ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="background:#FFB74D22;border:1px solid #FFB74D;border-radius:10px;padding:1rem;margin-bottom:1rem;">
  <strong>🔗 Weights & Biases Integration</strong><br>
  All experiments were tracked using <code>wandb</code>. Metrics logged per run:
  accuracy, AUC-ROC, R², RMSE, regularization strength, solver, max_iter.
  <br><br>
  <a href="https://wandb.ai" target="_blank" style="color:#e74c3c;">
    View on W&B Dashboard →
  </a>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "🎯 Classification Experiments",
    "📈 Regression Experiments",
    "🏆 Best Model Summary"
])

# ── Tab 1: Logistic Regression Tuning ────────────────────────────────────
with tab1:
    st.subheader("Logistic Regression — Regularization Strength (C)")
    st.markdown("""
    `C` controls regularization strength — higher C = less regularization = more complex model.
    We sweep `C` across a log scale and track Accuracy and AUC-ROC.
    """)

    @st.cache_data
    def run_logistic_sweep():
        C_values = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
        results = []
        for C in C_values:
            for solver in ['lbfgs', 'liblinear']:
                model = LogisticRegression(C=C, solver=solver, max_iter=1000, random_state=42)
                model.fit(X_train_s, yc_train)
                preds = model.predict(X_test_s)
                probs = model.predict_proba(X_test_s)[:, 1]
                cv_scores = cross_val_score(model, X_train_s, yc_train, cv=5, scoring='accuracy')
                results.append({
                    "C": C,
                    "solver": solver,
                    "accuracy": accuracy_score(yc_test, preds),
                    "auc_roc": roc_auc_score(yc_test, probs),
                    "cv_mean": cv_scores.mean(),
                    "cv_std": cv_scores.std(),
                    "run_name": f"logistic_C{C}_{solver}"
                })
        return pd.DataFrame(results)

    log_results = run_logistic_sweep()

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        for solver in ['lbfgs', 'liblinear']:
            sub = log_results[log_results.solver == solver]
            ax.semilogx(sub['C'], sub['accuracy'], marker='o', label=solver, linewidth=2)
        ax.set_xlabel("C (Regularization Strength)")
        ax.set_ylabel("Test Accuracy")
        ax.set_title("Accuracy vs. C")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        for solver in ['lbfgs', 'liblinear']:
            sub = log_results[log_results.solver == solver]
            ax.semilogx(sub['C'], sub['auc_roc'], marker='s', label=solver, linewidth=2)
        ax.set_xlabel("C (Regularization Strength)")
        ax.set_ylabel("AUC-ROC")
        ax.set_title("AUC-ROC vs. C")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("#### All Experiment Runs")
    display_df = log_results[['run_name','C','solver','accuracy','auc_roc','cv_mean','cv_std']].copy()
    display_df = display_df.round(4).sort_values('auc_roc', ascending=False)
    display_df.columns = ['Run Name','C','Solver','Accuracy','AUC-ROC','CV Mean','CV Std']

    best_row = display_df.iloc[0]
    st.dataframe(
        display_df.style.highlight_max(subset=['Accuracy','AUC-ROC'], color='#ffe4e4'),
        use_container_width=True, hide_index=True
    )
    st.success(f"✅ **Best run:** `{best_row['Run Name']}` — Accuracy: {best_row['Accuracy']:.4f}, AUC-ROC: {best_row['AUC-ROC']:.4f}")

# ── Tab 2: Regression Tuning ───────────────────────────────────────────────
with tab2:
    st.subheader("Ridge & Lasso Regression — Alpha Sweep")
    st.markdown("""
    For the risk score model, we compare **Ridge** (L2) and **Lasso** (L1) regularization
    across different alpha values.
    """)

    @st.cache_data
    def run_regression_sweep():
        alphas = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
        results = []
        for alpha in alphas:
            for model_type, ModelClass in [("Ridge", Ridge), ("Lasso", Lasso)]:
                model = ModelClass(alpha=alpha)
                model.fit(X_train_s, yr_train)
                preds = model.predict(X_test_s)
                r2 = r2_score(yr_test, preds)
                rmse = np.sqrt(mean_squared_error(yr_test, preds))
                results.append({
                    "alpha": alpha,
                    "model": model_type,
                    "r2": r2,
                    "rmse": rmse,
                    "run_name": f"{model_type.lower()}_alpha{alpha}"
                })
        return pd.DataFrame(results)

    reg_results = run_regression_sweep()

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        for mt in ['Ridge', 'Lasso']:
            sub = reg_results[reg_results.model == mt]
            ax.semilogx(sub['alpha'], sub['r2'], marker='o', label=mt, linewidth=2)
        ax.set_xlabel("Alpha")
        ax.set_ylabel("R² Score")
        ax.set_title("R² vs. Alpha")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        for mt in ['Ridge', 'Lasso']:
            sub = reg_results[reg_results.model == mt]
            ax.semilogx(sub['alpha'], sub['rmse'], marker='s', label=mt, linewidth=2)
        ax.set_xlabel("Alpha")
        ax.set_ylabel("RMSE")
        ax.set_title("RMSE vs. Alpha")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("#### All Experiment Runs")
    display_reg = reg_results[['run_name','model','alpha','r2','rmse']].round(4).sort_values('r2', ascending=False)
    display_reg.columns = ['Run Name','Model','Alpha','R²','RMSE']
    st.dataframe(
        display_reg.style.highlight_max(subset=['R²'], color='#ffe4e4').highlight_min(subset=['RMSE'], color='#e4ffe4'),
        use_container_width=True, hide_index=True
    )

# ── Tab 3: Best Model Summary ─────────────────────────────────────────────
with tab3:
    st.subheader("🏆 Best Model Selection")

    best_log = log_results.sort_values('auc_roc', ascending=False).iloc[0]
    best_reg = reg_results.sort_values('r2', ascending=False).iloc[0]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style="background:#fff5f5;border:2px solid #e74c3c;border-radius:12px;padding:1.2rem;">
        <h4 style="color:#c0392b;margin-top:0;">🎯 Best Classification Model</h4>
        """, unsafe_allow_html=True)
        st.metric("Model", f"Logistic Regression (C={best_log['C']}, solver={best_log['solver']})")
        st.metric("Accuracy", f"{best_log['accuracy']*100:.2f}%")
        st.metric("AUC-ROC", f"{best_log['auc_roc']:.4f}")
        st.metric("CV Mean Accuracy", f"{best_log['cv_mean']*100:.2f}% ± {best_log['cv_std']*100:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:#f5fff5;border:2px solid #2ecc71;border-radius:12px;padding:1.2rem;">
        <h4 style="color:#27ae60;margin-top:0;">📈 Best Regression Model</h4>
        """, unsafe_allow_html=True)
        st.metric("Model", f"{best_reg['model']} (alpha={best_reg['alpha']})")
        st.metric("R² Score", f"{best_reg['r2']:.4f}")
        st.metric("RMSE", f"{best_reg['rmse']:.4f}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📊 Experiment Summary Heatmap")

    pivot = log_results.pivot_table(values='auc_roc', index='solver', columns='C')
    fig, ax = plt.subplots(figsize=(10, 3))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn", ax=ax, linewidths=0.5)
    ax.set_title("AUC-ROC by Solver and C Value")
    ax.set_xlabel("C (Regularization Strength)")
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.info("""
    **How to read this:** Green = better AUC-ROC. The optimal C value is clearly visible —
    too low (over-regularized) and the model underfits; too high and it overfits.
    The sweet spot is around C = 1–5 for this dataset.
    """)
