import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Paths
ROOT = Path.cwd()

FEATURE_DIR = ROOT / "results" / "features"
MODEL_DIR = ROOT / "results" / "models"

PCA_MODEL_PATH = (
    ROOT / "results" / "improvement_experiments"
    / "gamma_optimization" / "best_gamma_svm.pkl"
)

OUTPUT_DIR = (
    ROOT / "results" / "improvement_experiments"
    / "calibrated_ensemble"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load training and validation data
X_train = np.load(FEATURE_DIR / "train_features.npy")
y_train = np.load(FEATURE_DIR / "train_labels.npy")

X_val = np.load(FEATURE_DIR / "validation_features.npy")
y_val = np.load(FEATURE_DIR / "validation_labels.npy")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

# 3. Load existing models
original_model = joblib.load(MODEL_DIR / "svm_model.pkl")
original_scaler = joblib.load(MODEL_DIR / "scaler.pkl")
pca_model = joblib.load(PCA_MODEL_PATH)

X_train_original = original_scaler.transform(X_train)
X_val_original = original_scaler.transform(X_val)

# 4. Calibrate original SVM using training data
print("\nCalibrating Original SVM...")

original_calibrator = CalibratedClassifierCV(
    estimator=FrozenEstimator(original_model),
    method="sigmoid"
)

original_calibrator.fit(X_train_original, y_train)

print("Original SVM calibration completed.")

# 5. Calibrate PCA + SVM using training data
print("\nCalibrating PCA + SVM...")

pca_calibrator = CalibratedClassifierCV(
    estimator=FrozenEstimator(pca_model),
    method="sigmoid"
)

pca_calibrator.fit(X_train, y_train)

print("PCA + SVM calibration completed.")

# 6. Generate validation probabilities
original_prob = original_calibrator.predict_proba(X_val_original)
pca_prob = pca_calibrator.predict_proba(X_val)

classes = original_calibrator.classes_

if not np.array_equal(classes, pca_calibrator.classes_):
    raise ValueError("The class orders of the two models do not match.")

# 7. Evaluation function
def evaluate(name, probabilities):
    predictions = classes[np.argmax(probabilities, axis=1)]

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions) * 100,
        "Macro Precision": precision_score(
            y_val, predictions, average="macro", zero_division=0
        ) * 100,
        "Macro Recall": recall_score(
            y_val, predictions, average="macro", zero_division=0
        ) * 100,
        "Macro F1": f1_score(
            y_val, predictions, average="macro", zero_division=0
        ) * 100
    }

# 8. Evaluate individual models
results = []

results.append(
    evaluate("Calibrated Original SVM", original_prob)
)

results.append(
    evaluate("Calibrated PCA SVM", pca_prob)
)

# 9. Test ensemble weights
print("\nTesting ensemble weights...")

for original_weight in np.arange(0, 1.01, 0.05):
    pca_weight = 1.0 - original_weight

    combined_prob = (
        original_weight * original_prob
        + pca_weight * pca_prob
    )

    results.append(
        evaluate(
            f"Original {original_weight:.2f} + PCA {pca_weight:.2f}",
            combined_prob
        )
    )

# 10. Sort and display results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

csv_path = OUTPUT_DIR / "ensemble_validation_results.csv"
results_df.to_csv(csv_path, index=False)

print("\n========== VALIDATION RESULTS ==========")
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

print("\n========== BEST VALIDATION RESULT ==========")
print(results_df.iloc[0].to_string())

# 11. Save calibrated models
joblib.dump(
    {
        "original_calibrator": original_calibrator,
        "pca_calibrator": pca_calibrator,
        "classes": classes
    },
    OUTPUT_DIR / "calibrated_models.pkl"
)

print("\nCalibration and ensemble experiment completed.")
print("Results saved:", csv_path)
print("Models saved:", OUTPUT_DIR / "calibrated_models.pkl")
