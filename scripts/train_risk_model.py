import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.xgboost

def generate_synthetic_data(samples=2000):
    np.random.seed(42)
    amounts = np.random.exponential(scale=15000, size=samples)
    velocity = np.random.poisson(lam=2, size=samples)
    hist_flag = np.random.choice([0, 1], p=[0.92, 0.08], size=samples)
    
    df = pd.DataFrame({
        "amount": amounts,
        "velocity": velocity,
        "hist_flag": hist_flag
    })
    
    risk_score = (df["amount"] * 0.00002) + (df["velocity"] * 0.15) + (df["hist_flag"] * 0.5)
    df["high_risk"] = (risk_score > 0.6).astype(int)
    return df

def train_and_register():
    # Upgrade to an explicit database backend to eliminate the deprecation warning
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("FinTech_Risk_Orchestration")
    
    df = generate_synthetic_data()
    X = df[["amount", "velocity", "hist_flag"]]
    y = df["high_risk"]
    
    # FIX: Corrected parameter keyword to test_size
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    with mlflow.start_run() as run:
        model = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42)
        model.fit(X_train, y_train)
        
        accuracy = float(model.score(X_test, y_test))
        
        mlflow.log_param("max_depth", 3)
        mlflow.log_metric("accuracy", accuracy)
        
        # Log and register artifact mapping
        mlflow.xgboost.log_model(
            xgb_model=model,
            artifact_path="risk_model",
            registered_model_name="TransactionRiskClassifier"
        )
        print(f"\n[SUCCESS] Model trained and registered via SQLite registry.")
        print(f"Run ID: {run.info.run_id} | Validation Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    train_and_register()