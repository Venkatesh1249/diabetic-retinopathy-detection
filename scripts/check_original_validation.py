import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

X_val = np.load("results/features/validation_features.npy")
y_val = np.load("results/features/validation_labels.npy")

scaler = joblib.load("results/models/scaler.pkl")
svm = joblib.load("results/models/svm_model.pkl")

X_val_scaled = scaler.transform(X_val)
predictions = svm.predict(X_val_scaled)

print("ORIGINAL MODEL - VALIDATION RESULTS")
print("-----------------------------------")
print(f"Accuracy: {accuracy_score(y_val, predictions) * 100:.2f}%")
print(f"Macro F1: {f1_score(y_val, predictions, average='macro') * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_val, predictions, zero_division=0))
