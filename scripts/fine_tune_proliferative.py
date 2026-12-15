import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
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

OUTPUT_DIR = MODEL_DIR / "proliferative_tuning"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load validation data
X_val = np.load(FEATURE_DIR / "validation_features.npy")
y_val = np.load(FEATURE_DIR / "validation_labels.npy")

# 3. Load calibrated models
saved = joblib.load(MODEL_DIR / "calibrated_models.pkl")

original_calibrator = saved["original_calibrator"]
pca_calibrator = saved["pca_calibrator"]
classes = saved["classes"]

scaler = joblib.load(
    ROOT / "results" / "models" / "scaler.pkl"
)

# 4. Generate model probabilities
X_val_original = scaler.transform(X_val)

original_prob = original_calibrator.predict_proba(
    X_val_original
)

pca_prob = pca_calibrator.predict_proba(X_val)

# 5. Combine models with 30:70 weights
ensemble_prob = (
    0.30 * original_prob
    + 0.70 * pca_prob
)

class4_index = np.where(classes == 4)[0][0]

# 6. Evaluate each adjustment factor
def evaluate(factor):

    adjusted_prob = ensemble_prob.copy()

    adjusted_prob[:, class4_index] *= factor

    predictions = classes[
        np.argmax(adjusted_prob, axis=1)
    ]

    return {
        "Factor": factor,
        "Accuracy": accuracy_score(
            y_val, predictions
        ) * 100,
        "Macro Precision": precision_score(
            y_val, predictions,
            average="macro", zero_division=0
        ) * 100,
        "Macro Recall": recall_score(
            y_val, predictions,
            average="macro", zero_division=0
        ) * 100,
        "Macro F1": f1_score(
            y_val, predictions,
            average="macro", zero_division=0
        ) * 100,
        "Proliferative Precision": precision_score(
            y_val == 4, predictions == 4,
            zero_division=0
        ) * 100,
        "Proliferative Recall": recall_score(
            y_val == 4, predictions == 4,
            zero_division=0
        ) * 100
    }

# 7. Test factors around 1.50
factors = [1.40, 1.45, 1.50, 1.55, 1.60, 1.65, 1.70]

results = []

print("\n========== PROLIFERATIVE DR TUNING ==========")

for factor in factors:

    result = evaluate(factor)
    results.append(result)

    print(
        f"Factor: {factor:.2f} | "
        f"Accuracy: {result['Accuracy']:.2f}% | "
        f"Macro Recall: {result['Macro Recall']:.2f}% | "
        f"Macro F1: {result['Macro F1']:.2f}% | "
        f"Proliferative Precision: {result['Proliferative Precision']:.2f}% | "
        f"Proliferative Recall: {result['Proliferative Recall']:.2f}%"
    )

# 8. Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "proliferative_fine_tuning_results.csv",
    index=False
)

print("\n========== COMPLETE RESULTS ==========")

print(results_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.2f}"
))

# 9. Best result by Macro F1
best = results_df.loc[
    results_df["Macro F1"].idxmax()
]

print("\n========== BEST RESULT BY MACRO F1 ==========")
print(best.to_string())

print("\nResults saved to:")
print(OUTPUT_DIR)
