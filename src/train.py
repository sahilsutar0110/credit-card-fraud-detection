
import mlflow
import mlflow.sklearn
from data_preprocessing import load_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load data
df = load_data("data/raw/creditcard.csv")

# Features & target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)



from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=577,
    random_state=42,
    eval_metric='logloss'
)

from sklearn.metrics import classification_report, roc_auc_score
from sklearn.metrics import confusion_matrix
# Train model
with mlflow.start_run():

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_prob = model.predict_proba(X_test)[:, 1]

    threshold = 0.3
    y_pred = (y_prob > threshold).astype(int)

    # Metrics
    roc_auc = roc_auc_score(y_test, y_prob)

    # Log parameters
    mlflow.log_param("model_type", "XGBoost")
    mlflow.log_param("threshold", threshold)
    mlflow.log_param("n_estimators", 200)

    # Log metrics
    mlflow.log_metric("roc_auc", roc_auc)

    # Log model
    mlflow.sklearn.log_model(model, "fraud_model")

    print("\nMLflow tracking completed!")

# Predictions
y_prob = model.predict_proba(X_test)[:, 1]

threshold = 0.3
y_pred = (y_prob > threshold).astype(int)


# Evaluation
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

import joblib

# Save model
joblib.dump(model, "models/fraud_model.pkl")

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel and scaler saved successfully!")