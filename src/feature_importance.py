import joblib
import matplotlib.pyplot as plt
from xgboost import plot_importance

# Load model
model = joblib.load("models/fraud_model.pkl")

# Plot feature importance
plot_importance(model, max_num_features=10)

plt.title("Top 10 Important Features")
plt.show()