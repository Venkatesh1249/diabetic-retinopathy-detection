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
    MODEL_DIR / "proliferative_tuning"
    / "final_adjusted_ensemble_report"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load validation data
X_val = np.load(FEATURE_DIR / "validation_features.npy")
y_val = np.load(FEATURE_DIR / "validation_labels.npy")

# 2. Load calibrated models
saved = joblib.load(MODEL_DIR / "calibrated_models.pkl")

original_calibrator = saved["original_calibrator"]
pca_calibrator = saved["pca_calibrator"]
classes = np.asarray(saved["classes"])

scaler = joblib.load(
    ROOT / "results" / "models" / "scaler.pkl"
)

# 3. Generate predictions from both models
X_val_original = scaler.transform(X_val)

original_prob = original_calibrator.predict_proba(
    X_val_original
)

pca_prob = pca_calibrator.predict_proba(X_val)

# 4. Combine using 30:70 weights
ensemble_prob = (
    0.30 * original_prob
    + 0.70 * pca_prob
)

# 5. Apply Proliferative DR adjustment
FACTOR = 1.50

class4_index = np.where(classes == 4)[0][0]

adjusted_prob = ensemble_prob.copy()
adjusted_prob[:, class4_index] *= FACTOR

predictions = classes[
    np.argmax(adjusted_prob, axis=1)
]

# 6. Calculate overall metrics
accuracy = accuracy_score(y_val, predictions) * 100

macro_precision = precision_score(
    y_val, predictions,
    average="macro", zero_division=0
) * 100

macro_recall = recall_score(
    y_val, predictions,
    average="macro", zero_division=0
) * 100

macro_f1 = f1_score(
    y_val, predictions,
    average="macro", zero_division=0
) * 100

weighted_f1 = f1_score(
    y_val, predictions,
    average="weighted", zero_division=0
) * 100

print("\n========== FINAL ADJUSTED ENSEMBLE ==========")
print("Ensemble weights: Original 30% + PCA 70%")
print(f"Proliferative DR adjustment factor: {FACTOR:.2f}")
print(f"Accuracy:          {accuracy:.2f}%")
print(f"Macro Precision:   {macro_precision:.2f}%")
print(f"Macro Recall:      {macro_recall:.2f}%")
print(f"Macro F1:          {macro_f1:.2f}%")
print(f"Weighted F1:       {weighted_f1:.2f}%")

# 7. Detailed classification report
class_names = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

report_dict = classification_report(
    y_val,
    predictions,
    labels=classes,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

print("\n========== CLASSIFICATION REPORT ==========")
print(
    classification_report(
        y_val,
        predictions,
        labels=classes,
        target_names=class_names,
        zero_division=0
    )
)

report_df.to_csv(
    OUTPUT_DIR / "adjusted_ensemble_classification_report.csv"
)

# 8. Confusion matrix
cm = confusion_matrix(
    y_val,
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
    OUTPUT_DIR / "adjusted_ensemble_confusion_matrix.csv"
)

# 9. Save overall metrics
metrics_df = pd.DataFrame([{
    "Model": "30_70_Adjusted_Ensemble",
    "Original_Weight": 0.30,
    "PCA_Weight": 0.70,
    "Proliferative_Adjustment_Factor": FACTOR,
    "Accuracy": accuracy,
    "Macro_Precision": macro_precision,
    "Macro_Recall": macro_recall,
    "Macro_F1": macro_f1,
    "Weighted_F1": weighted_f1
}])

metrics_df.to_csv(
    OUTPUT_DIR / "adjusted_ensemble_overall_metrics.csv",
    index=False
)

# 10. Save actual and predicted labels
predictions_df = pd.DataFrame({
    "Actual_Label": y_val,
    "Predicted_Label": predictions,
    "Actual_Class": [
        class_names[int(x)] for x in y_val
    ],
    "Predicted_Class": [
        class_names[int(x)] for x in predictions
    ],
    "Correct": y_val == predictions
})

predictions_df.to_csv(
    OUTPUT_DIR / "adjusted_ensemble_validation_predictions.csv",
    index=False
)

print("\n========== REPORT FILES SAVED ==========")

for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)

print("\nOutput directory:")
print(OUTPUT_DIR)
