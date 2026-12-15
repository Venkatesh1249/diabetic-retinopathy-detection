import numpy as np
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

# Load original test features and labels
X_original = np.load("results/features/test_features.npy")
y_original = np.load("results/features/test_labels.npy")

# Load fine-tuned test features and labels
NEW_DIR = Path("results/improvement_experiments/fine_tuned_features")

X_new = np.load(NEW_DIR / "test_features.npy")
y_new = np.load(NEW_DIR / "test_labels.npy")

# Verify that both models use identical test labels
if not np.array_equal(y_original, y_new):
    raise ValueError("Test labels do not match. Stop comparison.")

# Load original model
original_scaler = joblib.load("results/models/scaler.pkl")
original_svm = joblib.load("results/models/svm_model.pkl")

# Original predictions
X_original_scaled = original_scaler.transform(X_original)
original_predictions = original_svm.predict(X_original_scaled)

# Load new model (scaler is already inside pipeline)
new_model = joblib.load(
    "results/improvement_experiments/fine_tuned_svm/fine_tuned_svm_pipeline.pkl"
)

new_predictions = new_model.predict(X_new)

# Calculate metrics
models = {
    "Original ResNet50 + SVM": original_predictions,
    "Fine-tuned ResNet50 + SVM": new_predictions
}

results = []

for name, predictions in models.items():

    accuracy = accuracy_score(y_original, predictions) * 100
    precision = precision_score(
        y_original, predictions, average="macro", zero_division=0
    ) * 100
    recall = recall_score(
        y_original, predictions, average="macro", zero_division=0
    ) * 100
    macro_f1 = f1_score(
        y_original, predictions, average="macro", zero_division=0
    ) * 100
    weighted_f1 = f1_score(
        y_original, predictions, average="weighted", zero_division=0
    ) * 100

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1
    })

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Macro Precision: {precision:.2f}%")
    print(f"Macro Recall: {recall:.2f}%")
    print(f"Macro F1: {macro_f1:.2f}%")
    print(f"Weighted F1: {weighted_f1:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_original,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_original, predictions))

# Save comparison
import pandas as pd

comparison = pd.DataFrame(results)

output_dir = Path("results/improvement_experiments/final_comparison")
output_dir.mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    output_dir / "original_vs_finetuned.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)
print(comparison.to_string(index=False))

print("\nComparison saved to:")
print(output_dir / "original_vs_finetuned.csv")

best_accuracy = comparison.loc[
    comparison["Accuracy"].idxmax()
]

print("\nHigher test accuracy:")
print(best_accuracy["Model"])
print(f"Accuracy: {best_accuracy['Accuracy']:.2f}%")
