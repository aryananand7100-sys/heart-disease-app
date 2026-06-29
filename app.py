import streamlit as st

st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    [data-testid="stSidebarNav"] { display: none; }
    .block-container { padding-top: 2rem; }
    .stMetric { background: #fff5f5; border-radius: 10px; padding: 0.5rem; }
</style>
""", unsafe_allow_html=True)

pages = {
    "🏠 Introduction": "pages/1_Introduction.py",
    "📊 Data Visualization": "pages/2_Visualization.py",
    "🔮 Prediction": "pages/3_Prediction.py",
    "🧠 AI Explainability": "pages/4_Explainability.py",
    "⚙️ Hyperparameter Tuning": "pages/5_Hyperparameter.py",
    "✅ Conclusion": "pages/6_Conclusion.py",
}

with st.sidebar:
    st.markdown("## ❤️ Heart Disease\nRisk Predictor")
    st.markdown("---")
    selection = st.radio("Navigate", list(pages.keys()), label_visibility="collapsed")
    st.markdown("---")
    st.caption("NYU Data Science · Final Project")

page_map = {
    "🏠 Introduction": "intro",
    "📊 Data Visualization": "viz",
    "🔮 Prediction": "pred",
    "🧠 AI Explainability": "xai",
    "⚙️ Hyperparameter Tuning": "hp",
    "✅ Conclusion": "conc",
}

if "page" not in st.session_state:
    st.session_state.page = "intro"

key = page_map[selection]

if key == "intro":
    exec(open("pages/1_Introduction.py").read())
elif key == "viz":
    exec(open("pages/2_Visualization.py").read())
elif key == "pred":
    exec(open("pages/3_Prediction.py").read())
elif key == "xai":
    exec(open("pages/4_Explainability.py").read())
elif key == "hp":
    exec(open("pages/5_Hyperparameter.py").read())
elif key == "conc":
    exec(open("pages/6_Conclusion.py").read())
