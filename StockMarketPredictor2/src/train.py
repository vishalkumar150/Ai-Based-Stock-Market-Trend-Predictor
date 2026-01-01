# src/train.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from config import PROCESSED_PATH, MODEL_PATH, SCALER_PATH, FEATURE_COLUMNS

def train():
    df = pd.read_csv(PROCESSED_PATH)

    X = df[FEATURE_COLUMNS].fillna(method='ffill').fillna(method='bfill').fillna(0)
    y = df["Target"]

    split = int(0.8 * len(df))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss"
    )
    model.fit(X_train_s, y_train)

    pred = model.predict(X_test_s)
    print("Train Accuracy:", accuracy_score(y_train, model.predict(X_train_s)))
    print("Test Accuracy:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Model saved.")

if __name__ == "__main__":
    train()
