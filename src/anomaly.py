from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import pandas as pd

def detect_anomalies(df):
    print("Detecting anomalies...")
    
    # Select only numeric columns
    numeric_df = df.select_dtypes(include=['number'])
    
    if numeric_df.empty:
        print("No numeric data for anomaly detection.")
        return
    scaler = StandardScaler()
    X = scaler.fit_transform(numeric_df)

    model = IsolationForest(contamination=0.05, random_state=42)
    preds = model.fit_predict(X)
    
    anomaly_count = list(preds).count(-1)
    print(f"Anomalies detected: {anomaly_count}")