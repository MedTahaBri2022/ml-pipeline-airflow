from fastapi import FastAPI
import joblib
import pandas as pd
import os

app = FastAPI(title="Customer Churn Scoring API")

MODEL_PATH = "models/model.pkl"

model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return {"message": "Customer Churn Scoring API is running"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict():
    if model is None:
        return {"error": "Model not found. Run pipeline first to generate models/model.pkl"}

    try:
        X_test = pd.read_csv("outputs/X_test.csv")
        sample = X_test.iloc[[0]]

        prediction = int(model.predict(sample)[0])
        probability = float(model.predict_proba(sample)[0][1])

        return {
            "prediction": prediction,
            "churn_probability": round(probability, 4)
        }
    except Exception as e:
        return {"error": str(e)}