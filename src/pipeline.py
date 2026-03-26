import os
import sqlite3
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DB_PATH = "churn.db"

def run_pipeline():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print("Step 1: Ingestion from SQLite...")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM customers", conn)
    conn.close()

    df.to_csv("outputs/raw_data.csv", index=False)
    print(f"Raw data saved: outputs/raw_data.csv | shape={df.shape}")

    print("Step 2: Preprocessing...")
    df = df.dropna()

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).fillna(df["Churn"])

    df = pd.get_dummies(df, drop_first=True)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train.to_csv("outputs/X_train.csv", index=False)
    X_test.to_csv("outputs/X_test.csv", index=False)
    y_train.to_csv("outputs/y_train.csv", index=False)
    y_test.to_csv("outputs/y_test.csv", index=False)

    print("Train/test files saved in outputs/")

    print("Step 3: Training...")
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, "models/model.pkl")
    print("Model saved: models/model.pkl")

    print("Step 4: Evaluation...")
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    with open("outputs/metrics.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)

    print(f"Accuracy: {acc:.4f}")
    print("Metrics saved: outputs/metrics.txt")

    print("Step 5: Sample Scoring...")
    sample = X_test.iloc[[0]]
    sample_pred = model.predict(sample)[0]
    sample_proba = model.predict_proba(sample)[0][1]

    with open("outputs/sample_prediction.txt", "w") as f:
        f.write(f"Prediction: {int(sample_pred)}\n")
        f.write(f"Probability: {float(sample_proba):.4f}\n")

    print(f"Sample prediction: {int(sample_pred)} | Probability: {float(sample_proba):.4f}")
    print("Sample scoring saved: outputs/sample_prediction.txt")


if __name__ == "__main__":
    run_pipeline()