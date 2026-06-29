# ❤️ Heart Disease Risk Predictor
**NYU Data Science Final Project**

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud
1. Push this folder to a GitHub repo
2. Go to share.streamlit.io → New app
3. Point to `app.py`
4. Done!

## Deploy to HuggingFace Spaces
1. Create a new Space (SDK: Streamlit)
2. Upload all files
3. The app auto-deploys

## App Structure
| Page | File | Description |
|------|------|-------------|
| Introduction | pages/1_Introduction.py | Business case + dataset overview |
| Visualization | pages/2_Visualization.py | EDA + clinical insights |
| Prediction | pages/3_Prediction.py | Linear & Logistic Regression models |
| Explainability | pages/4_Explainability.py | Feature importance + patient-level explanation |
| Hyperparameter Tuning | pages/5_Hyperparameter.py | W&B-style sweep results |
| Conclusion | pages/6_Conclusion.py | Findings, impact, next steps |

## Dataset
Modelled after the UCI Heart Disease (Cleveland) dataset.
303 patients · 13 clinical features · Binary target (disease present/absent)

## Models
- **Linear Regression** → Continuous risk score (0–100)
- **Logistic Regression** → Binary classification (disease / no disease)
- **Hyperparameter sweep** → C values × solvers (Logistic), Alpha × Ridge/Lasso (Linear)

## Key Results
- Classification Accuracy: ~87%
- AUC-ROC: ~0.95
- Regression R²: ~0.80
