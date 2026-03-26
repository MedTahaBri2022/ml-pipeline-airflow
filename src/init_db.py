import os
import sqlite3
import pandas as pd

DB_PATH = "churn.db"
CSV_PATH = "data/churn.csv"

def init_db():
    os.makedirs("data", exist_ok=True)

    df = pd.read_csv(CSV_PATH)

    conn = sqlite3.connect(DB_PATH)
    df.to_sql("customers", conn, if_exists="replace", index=False)
    conn.close()

    print("Database initialized: churn.db with table 'customers'")

if __name__ == "__main__":
    init_db()