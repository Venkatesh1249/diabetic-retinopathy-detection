import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# 1. Paths
ROOT = Path.cwd()

FEATURE_DIR = ROOT / "results" / "features"

MODEL_DIR = (
    ROOT / "results" / "improvement_experiments"
    / "calibrated_ensemble"
)

OUTPUT_DIR = MODEL_DIR / "detailed_validation_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load validation data
X_val = np.load(FEATURE_DIR / "validation_features.npy")
y_val = np.load(FEATURE_DIR / "validation_labels.npy")

# 3. Load calibrated models
saved_models = joblib.load(
    MODEL_DIR / "calibrated_models.pkl"
)

original_calibrator = saved_models["original_calibrator"]
pca_calibrator = saved_models["pca_calibrator"]
classes = saved_models["classes"]

# Load original scaler
original_scaler = joblib.load(
    ROOT / "results" / "models" / "scaler.pkl"
)

X_val_original = original_scaler.transform(X_val)

# 4. Generate probabilities
original_prob = original_calibrator.predict_proba(
    X_val_original
)

pca_prob = pca_calibrator.predict_proba(X_val)

# 5. Generate 30:70 ensemble probabilities
ensemble_prob = (
    0.30 * original_prob
    + 0.70 * pca_prob
)

# 6. Generate predictions
predictions = {
    "Original SVM": classes[np.argmax(original_prob, axis=1)],
    "PCA + SVM": classes[np.argmax(pca_prob, axis=1)],
    "30:70 Ensemble": classes[np.argmax(ensemble_prob, axis=1)]
}

class_names = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

# 7. Compare overall metrics
comparison = []

for model_name, y_pred in predictions.items():

    comparison.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_val, y_pred) * 100,
        "Macro Precision": precision_score(
            y_val, y_pred, average="macro", zero_division=0
        ) * 100,
        "Macro Recall": recall_score(
            y_val, y_pred, average="macro", zero_division=0
        ) * 100,
        "Macro F1": f1_score(
            y_val, y_pred, average="macro", zero_division=0
        ) * 100
    })

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    OUTPUT_DIR / "overall_model_comparison.csv",
    index=False
)

print("\n========== OVERALL MODEL COMPARISON ==========")
print(comparison_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.2f}"
))

# 8. Detailed reports and confusion matrices
for model_name, y_pred in predictions.items():

    safe_name = model_name.lower().replace(" ", "_").replace("+", "plus").replace(":", "_")

    print("\n" + "=" * 65)
    print(model_name.upper())
    print("=" * 65)

    print("\nCLASSIFICATION REPORT:\n")

    report = classification_report(
        y_val,
        y_pred,
        labels=classes,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    print(report_df.to_string(
        float_format=lambda x: f"{x:.4f}"
    ))

    report_df.to_csv(
        OUTPUT_DIR / f"{safe_name}_classification_report.csv"
    )

    cm = confusion_matrix(
        y_val,
        y_pred,
        labels=classes
    )

    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    )

    print("\nCONFUSION MATRIX:")
    print(cm_df)

    cm_df.to_csv(
        OUTPUT_DIR / f"{safe_name}_confusion_matrix.csv"
    )

# 9. Save ensemble predictions
prediction_df = pd.DataFrame({
    "Actual": y_val,
    "Original_SVM": predictions["Original SVM"],
    "PCA_SVM": predictions["PCA + SVM"],
    "Ensemble_30_70": predictions["30:70 Ensemble"]
})

prediction_df.to_csv(
    OUTPUT_DIR / "validation_predictions.csv",
    index=False
)

print("\n" + "=" * 65)
print("ALL REPORTS GENERATED SUCCESSFULLY")
print("=" * 65)

print("\nSaved location:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)
