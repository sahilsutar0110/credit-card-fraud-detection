# 💳 Credit Card Fraud Detection System

An End-to-End Machine Learning Project for detecting fraudulent credit card transactions using **XGBoost**, **FastAPI**, **MLflow**, and **Docker**.

---

# 🚀 Project Overview

This project predicts whether a credit card transaction is **Fraudulent** or **Legitimate** using Machine Learning.

The system includes:

- Data Preprocessing
- Feature Scaling
- Model Training using XGBoost
- Model Evaluation
- REST API using FastAPI
- MLflow Experiment Tracking
- Docker Containerization

---

# 📂 Project Structure

```bash
credit-card-fraud-detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── fraud_model.pkl
│   └── scaler.pkl
│
├── mlruns/
│
├── src/
│   ├── app.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── data_preprocessing.py
│   ├── feature_importance.py
│   └── test.py
│
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

---

# 📊 Dataset Information

- Dataset: Credit Card Fraud Detection Dataset
- Total Transactions: 284,807
- Fraud Transactions: 492
- Features: 30
- Target Column: `Class`

---

# ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Handling |
| NumPy | Numerical Operations |
| Scikit-learn | ML Utilities |
| XGBoost | Machine Learning Model |
| FastAPI | API Development |
| MLflow | Experiment Tracking |
| Docker | Containerization |
| Matplotlib | Visualization |
| Joblib | Model Saving |

---

# 🧠 Machine Learning Model

## Model Used
- XGBoost Classifier

## Why XGBoost?
- Handles imbalanced datasets effectively
- High performance
- Better fraud detection accuracy

---

# 📈 Model Performance

## Classification Report

| Metric | Fraud Class |
|---|---|
| Precision | 0.86 |
| Recall | 0.85 |
| F1-Score | 0.85 |

## ROC-AUC Score

```bash
0.9682
```

## Confusion Matrix

```bash
[[56850    14]
 [   15    83]]
```

---

# 🔄 Workflow

```text
Data Collection
       ↓
Data Preprocessing
       ↓
Feature Scaling
       ↓
Train-Test Split
       ↓
Model Training (XGBoost)
       ↓
Model Evaluation
       ↓
Save Model & Scaler
       ↓
FastAPI Deployment
       ↓
Docker Containerization
```

---

# ▶️ How to Run Project

## 1️⃣ Clone Repository

```bash
git clone https://github.com/sahilsutar0110/credit-card-fraud-detection.git
```

---

## 2️⃣ Create Virtual Environment

```bash
python -m venv venv
```

Activate Environment:

### Windows
```bash
venv\Scripts\activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🏋️ Train Model

```bash
python src/train.py
```

---

# 🔮 Run Prediction

```bash
python src/predict.py
```

---

# 🌐 Run FastAPI Server

```bash
uvicorn src.app:app --reload
```

Open Browser:

```bash
http://127.0.0.1:8000/docs
```

---

# 📦 Docker Setup

## Build Docker Image

```bash
docker build -t fraud-detection-app .
```

## Run Docker Container

```bash
docker run -p 8000:8000 fraud-detection-app
```

---

# 📊 MLflow Tracking

## Run MLflow UI

```bash
mlflow ui
```

Open Browser:

```bash
http://127.0.0.1:5000
```

---

# 📌 API Endpoints

## Home Endpoint

```bash
GET /
```

### Response

```json
{
  "message": "Fraud Detection API is Running"
}
```

---

## Prediction Endpoint

```bash
POST /predict
```

### Sample Input

```json
{
  "Time": 10000,
  "V1": -1.23,
  "V2": 0.45,
  "Amount": 500
}
```

### Sample Output

```json
{
  "fraud_prediction": 1,
  "fraud_probability": 0.98
}
```

---

# 📷 Project Features

✅ Fraud Detection using XGBoost  
✅ REST API using FastAPI  
✅ Dockerized Application  
✅ MLflow Experiment Tracking  
✅ Feature Importance Visualization  
✅ Model Saving & Loading  
✅ End-to-End ML Pipeline  

---

# 🎯 Future Improvements

- Deploy on AWS / Render / Railway
- Add Streamlit Frontend
- Real-Time Fraud Detection
- CI/CD Pipeline
- Kubernetes Deployment

---

# 👨‍💻 Author

## Sahil Sutar

- Data Analyst & Machine Learning Enthusiast
- Passionate about AI, ML, and Data Science

### GitHub
https://github.com/sahilsutar0110

### LinkedIn
Add your LinkedIn profile here

---

# ⭐ If you like this project

Give this repository a ⭐ on GitHub!
