import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load test features and labels
test_X = np.load("results/features/test_features.npy")
test_y = np.load("results/features/test_labels.npy")

print("Test features:", test_X.shape)
print("Test labels:", test_y.shape)

# Load original ResNet50 + SVM model
original_svm = joblib.load("results/models/svm_model.pkl")
original_scaler = joblib.load("results/models/scaler.pkl")

# Load selected PCA + SVM model
improved_model = joblib.load(
    "results/improvement_experiments/gamma_optimization/best_gamma_svm.pkl"
)

# Original model predictions
original_test_X = original_scaler.transform(test_X)
original_predictions = original_svm.predict(original_test_X)

# Improved model predictions
improved_predictions = improved_model.predict(test_X)

# Function to calculate metrics
def calculate_metrics(y_true, predictions):
    return {
        "Accuracy": accuracy_score(y_true, predictions) * 100,
        "Macro Precision": precision_score(
            y_true, predictions, average="macro", zero_division=0
        ) * 100,
        "Macro Recall": recall_score(
            y_true, predictions, average="macro", zero_division=0
        ) * 100,
        "Macro F1": f1_score(
            y_true, predictions, average="macro", zero_division=0
        ) * 100,
        "Weighted F1": f1_score(
            y_true, predictions, average="weighted", zero_division=0
        ) * 100
    }

# Calculate results
original_metrics = calculate_metrics(test_y, original_predictions)
improved_metrics = calculate_metrics(test_y, improved_predictions)

comparison = pd.DataFrame(
    [
        {"Model": "Original ResNet50 + SVM", **original_metrics},
        {"Model": "ResNet50 + PCA + SVM (Gamma 0.0005)", **improved_metrics}
    ]
)

# Display results
print("\n========== TEST PERFORMANCE COMPARISON ==========")
print(comparison.round(2).to_string(index=False))

print("\n========== ORIGINAL MODEL REPORT ==========")
print(classification_report(
    test_y, original_predictions, zero_division=0
))

print("Original Model Confusion Matrix:")
print(confusion_matrix(test_y, original_predictions))

print("\n========== IMPROVED MODEL REPORT ==========")
print(classification_report(
    test_y, improved_predictions, zero_division=0
))

print("Improved Model Confusion Matrix:")
print(confusion_matrix(test_y, improved_predictions))

# Save results
output_dir = Path("results/model_comparison")
output_dir.mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    output_dir / "final_test_model_comparison.csv",
    index=False
)

with open(
    output_dir / "final_test_evaluation_reports.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write("ORIGINAL RESNET50 + SVM\n")
    file.write(classification_report(
        test_y, original_predictions, zero_division=0
    ))
    file.write("\nOriginal Confusion Matrix:\n")
    file.write(str(confusion_matrix(test_y, original_predictions)))

    file.write("\n\nIMPROVED RESNET50 + PCA + SVM\n")
    file.write(classification_report(
        test_y, improved_predictions, zero_division=0
    ))
    file.write("\nImproved Confusion Matrix:\n")
    file.write(str(confusion_matrix(test_y, improved_predictions)))

print("\nEvaluation completed!")
print("Comparison saved:")
print(output_dir / "final_test_model_comparison.csv")
print("Reports saved:")
print(output_dir / "final_test_evaluation_reports.txt")
