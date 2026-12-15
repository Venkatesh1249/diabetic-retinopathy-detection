import numpy as np
import joblib
import csv
from pathlib import Path
from itertools import product

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = ROOT / "results" / "features"
SAVE_DIR = ROOT / "results" / "improvement_experiments" / "pca_svm_probability"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Load training and validation data only
X_train = np.load(FEATURE_DIR / "train_features.npy")
y_train = np.load(FEATURE_DIR / "train_labels.npy")
X_val = np.load(FEATURE_DIR / "validation_features.npy")
y_val = np.load(FEATURE_DIR / "validation_labels.npy")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

# Train a separate probability-enabled PCA + SVM model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=256, random_state=42)),
    ("svm", SVC(
        kernel="rbf",
        C=1,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42
    ))
])

print("\nTraining probability-based PCA + SVM...")
model.fit(X_train, y_train)

# Get validation probabilities
probabilities = model.predict_proba(X_val)
classes = model.named_steps["svm"].classes_

print("\nClass order:", classes)

# Normal probability prediction
normal_predictions = classes[np.argmax(probabilities, axis=1)]

normal_accuracy = accuracy_score(y_val, normal_predictions)
normal_macro_f1 = f1_score(
    y_val, normal_predictions, average="macro"
)

print("\nNORMAL PROBABILITY RESULTS")
print("Accuracy:", round(normal_accuracy * 100, 2), "%")
print("Macro F1:", round(normal_macro_f1 * 100, 2), "%")

# Try modest probability adjustments for Severe and Proliferative DR.
# Class order is 0, 1, 2, 3, 4.
results = []

for severe_weight, proliferative_weight in product(
    [1.0, 1.15, 1.30],
    [1.0, 1.15, 1.30]
):
    multipliers = np.array([
        1.0, 1.0, 1.0, severe_weight, proliferative_weight
    ])

    adjusted_probabilities = probabilities * multipliers
    predictions = classes[np.argmax(adjusted_probabilities, axis=1)]

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro")

    results.append({
        "severe_weight": severe_weight,
        "proliferative_weight": proliferative_weight,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "predictions": predictions
    })

# Select the highest Macro F1 among adjustments.
best = max(results, key=lambda item: item["macro_f1"])

print("\nBEST ADJUSTED PROBABILITY RESULTS")
print("Severe DR multiplier:", best["severe_weight"])
print("Proliferative DR multiplier:", best["proliferative_weight"])
print("Accuracy:", round(best["accuracy"] * 100, 2), "%")
print("Macro F1:", round(best["macro_f1"] * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_val, best["predictions"], zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, best["predictions"]))

# Save comparison results
csv_path = SAVE_DIR / "probability_comparison.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Severe_weight",
        "Proliferative_weight",
        "Validation_accuracy",
        "Validation_macro_f1"
    ])

    for result in results:
        writer.writerow([
            result["severe_weight"],
            result["proliferative_weight"],
            result["accuracy"],
            result["macro_f1"]
        ])

# Save the separately trained model
model_path = SAVE_DIR / "pca_svm_probability_pipeline.pkl"
joblib.dump(model, model_path)

print("\nModel saved:", model_path)
print("Comparison saved:", csv_path)
print("\nExperiment completed successfully.")
