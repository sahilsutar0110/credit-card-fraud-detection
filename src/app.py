from fastapi import FastAPI
import joblib
import pandas as pd

# Load model and scaler
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Create FastAPI app
app = FastAPI()

@app.get("/")
def home():
    return {"message": "Fraud Detection API is Running"}

@app.post("/predict")
def predict(data: dict):

    # Convert input to dataframe
    df = pd.DataFrame([data])

    # Scale data
    df_scaled = scaler.transform(df)

    # Predict
    prediction = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0][1]

    return {
        "fraud_prediction": int(prediction),
        "fraud_probability": float(probability)
    }