import os
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

X_test = np.load(os.path.join(BASE_DIR, "results", "features", "test_features.npy"))
y_test = np.load(os.path.join(BASE_DIR, "results", "features", "test_labels.npy"))

print("Test features:", X_test.shape)
print("Test labels:", y_test.shape)

# Original SVM
scaler = joblib.load(os.path.join(BASE_DIR, "results", "models", "scaler.pkl"))
original_svm = joblib.load(os.path.join(BASE_DIR, "results", "models", "svm_model.pkl"))

X_test_scaled = scaler.transform(X_test)
original_predictions = original_svm.predict(X_test_scaled)

# Improved ResNet50 + SVM
improved_model = joblib.load(
    os.path.join(BASE_DIR, "results", "improved_svm", "best_resnet50_svm_v2.pkl")
)
improved_predictions = improved_model.predict(X_test)

print("\n========== ORIGINAL SVM RESULTS ==========")
print("Accuracy:", round(accuracy_score(y_test, original_predictions) * 100, 2), "%")
print("Macro F1:", round(f1_score(y_test, original_predictions, average="macro") * 100, 2), "%")
print(classification_report(y_test, original_predictions, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, original_predictions))

print("\n========== IMPROVED RESNET50 + SVM RESULTS ==========")
print("Accuracy:", round(accuracy_score(y_test, improved_predictions) * 100, 2), "%")
print("Macro F1:", round(f1_score(y_test, improved_predictions, average="macro") * 100, 2), "%")
print(classification_report(y_test, improved_predictions, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, improved_predictions))
