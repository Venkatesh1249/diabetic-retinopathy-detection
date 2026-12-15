import joblib
import numpy as np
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

ROOT = Path.cwd()

FEATURE_DIR = ROOT / "results" / "features"

MODEL_DIR = (
    ROOT / "results" / "improvement_experiments"
    / "calibrated_ensemble"
)

OUTPUT_DIR = (
    ROOT / "results" / "improvement_experiments"
    / "calibrated_ensemble"
    / "final_test_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load test data
X_test = np.load(FEATURE_DIR / "test_features.npy")
y_test = np.load(FEATURE_DIR / "test_labels.npy")

print("Test features:", X_test.shape)
print("Test labels:", y_test.shape)

# 2. Load calibrated models
saved = joblib.load(MODEL_DIR / "calibrated_models.pkl")

original_calibrator = saved["original_calibrator"]
pca_calibrator = saved["pca_calibrator"]
classes = np.asarray(saved["classes"])

scaler = joblib.load(
    ROOT / "results" / "models" / "scaler.pkl"
)

# 3. Original SVM predictions
X_test_original = scaler.transform(X_test)

original_prob = original_calibrator.predict_proba(
    X_test_original
)

# 4. PCA + SVM predictions
pca_prob = pca_calibrator.predict_proba(X_test)

# 5. Combine using fixed 30:70 weights
ensemble_prob = (
    0.30 * original_prob
    + 0.70 * pca_prob
)

# 6. Apply fixed Proliferative DR adjustment
FACTOR = 1.50

class4_index = np.where(classes == 4)[0][0]

adjusted_prob = ensemble_prob.copy()
adjusted_prob[:, class4_index] *= FACTOR

predictions = classes[
    np.argmax(adjusted_prob, axis=1)
]

# 7. Calculate metrics
accuracy = accuracy_score(y_test, predictions) * 100

macro_precision = precision_score(
    y_test, predictions,
    average="macro", zero_division=0
) * 100

macro_recall = recall_score(
    y_test, predictions,
    average="macro", zero_division=0
) * 100

macro_f1 = f1_score(
    y_test, predictions,
    average="macro", zero_division=0
) * 100

weighted_f1 = f1_score(
    y_test, predictions,
    average="weighted", zero_division=0
) * 100

print("\n========== ADJUSTED ENSEMBLE TEST RESULTS ==========")
print("Original SVM weight: 30%")
print("PCA + SVM weight: 70%")
print("Proliferative adjustment factor:", FACTOR)

print(f"Accuracy:        {accuracy:.2f}%")
print(f"Macro Precision: {macro_precision:.2f}%")
print(f"Macro Recall:    {macro_recall:.2f}%")
print(f"Macro F1:        {macro_f1:.2f}%")
print(f"Weighted F1:     {weighted_f1:.2f}%")

# 8. Classification report
class_names = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

report = classification_report(
    y_test,
    predictions,
    labels=classes,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=class_names,
        zero_division=0
    )
)

report_df.to_csv(
    OUTPUT_DIR / "ensemble_test_classification_report.csv"
)

# 9. Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=classes
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)

print("\n========== CONFUSION MATRIX ==========")
print(cm_df)

cm_df.to_csv(
    OUTPUT_DIR / "ensemble_test_confusion_matrix.csv"
)

# 10. Save overall metrics
metrics_df = pd.DataFrame([{
    "Model": "Adjusted_30_70_Ensemble",
    "Original_Weight": 0.30,
    "PCA_Weight": 0.70,
    "Proliferative_Adjustment": FACTOR,
    "Accuracy": accuracy,
    "Macro_Precision": macro_precision,
    "Macro_Recall": macro_recall,
    "Macro_F1": macro_f1,
    "Weighted_F1": weighted_f1
}])

metrics_df.to_csv(
    OUTPUT_DIR / "ensemble_test_overall_metrics.csv",
    index=False
)

# 11. Save predictions
predictions_df = pd.DataFrame({
    "Actual_Label": y_test,
    "Predicted_Label": predictions,
    "Actual_Class": [
        class_names[int(x)] for x in y_test
    ],
    "Predicted_Class": [
        class_names[int(x)] for x in predictions
    ],
    "Correct": y_test == predictions
})

predictions_df.to_csv(
    OUTPUT_DIR / "ensemble_test_predictions.csv",
    index=False
)

print("\n========== SAVED FILES ==========")

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nTest evaluation completed.")
