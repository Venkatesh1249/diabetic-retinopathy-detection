import numpy as np
import joblib
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# File paths
base = Path("results/vit_b16")
feature_dir = base / "features"
model_path = base / "models/vit_b16_svm.pkl"
report_dir = base / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

print("Loading final ViT-B/16 + SVM model...")
model = joblib.load(model_path)

print("Loading test features...")
X_test = np.load(feature_dir / "test_features.npy")
y_test = np.load(feature_dir / "test_labels.npy")

print("Test features:", X_test.shape)
print("Test labels:", y_test.shape)

# Final predictions
print("\nGenerating final predictions...")
y_pred = model.predict(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

class_names = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2, 3, 4],
    target_names=class_names,
    zero_division=0
)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4])

print("\n========== FINAL TEST RESULTS ==========")
print(f"Accuracy:       {accuracy * 100:.2f}%")
print(f"Macro Precision:{precision * 100:.2f}%")
print(f"Macro Recall:   {recall * 100:.2f}%")
print(f"Macro F1:       {macro_f1 * 100:.2f}%")
print(f"Weighted F1:    {weighted_f1 * 100:.2f}%")

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# Save detailed report
report_text = f"""
FINAL TEST EVALUATION
Model: ViT-B/16 + SVM

Accuracy: {accuracy * 100:.2f}%
Macro Precision: {precision * 100:.2f}%
Macro Recall: {recall * 100:.2f}%
Macro F1: {macro_f1 * 100:.2f}%
Weighted F1: {weighted_f1 * 100:.2f}%

CLASSIFICATION REPORT
{report}

CONFUSION MATRIX
{cm}
"""

report_file = report_dir / "final_test_report.txt"
report_file.write_text(report_text, encoding="utf-8")

# Save individual predictions
prediction_df = pd.DataFrame({
    "Actual_Label": y_test,
    "Predicted_Label": y_pred,
    "Actual_Class": [class_names[i] for i in y_test],
    "Predicted_Class": [class_names[i] for i in y_pred],
    "Correct": y_test == y_pred
})

prediction_file = report_dir / "final_test_predictions.csv"
prediction_df.to_csv(prediction_file, index=False)

# Save confusion matrix
cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)
cm_df.to_csv(report_dir / "final_confusion_matrix.csv")

print("\nFinal report saved:", report_file)
print("Individual predictions saved:", prediction_file)
print("Confusion matrix saved:", report_dir / "final_confusion_matrix.csv")

print("\nFINAL TEST EVALUATION COMPLETED.")
