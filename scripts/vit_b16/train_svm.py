from pathlib import Path
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT / "results" / "vit_b16" / "features"
MODEL_DIR = ROOT / "results" / "vit_b16" / "models"
REPORT_DIR = ROOT / "results" / "vit_b16" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading ViT-B/16 features...")

X_train = np.load(FEATURE_DIR / "train_features.npy")
y_train = np.load(FEATURE_DIR / "train_labels.npy")

X_val = np.load(FEATURE_DIR / "validation_features.npy")
y_val = np.load(FEATURE_DIR / "validation_labels.npy")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf"))
])

param_grid = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", 0.0001, 0.001, 0.01],
    "svm__class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    pipeline,
    param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=2,
    verbose=2
)

print("\nStarting ViT-B/16 + SVM tuning...")

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("\nBest parameters:", grid.best_params_)
print(f"Best CV Macro F1: {grid.best_score_ * 100:.2f}%")

# Validation evaluation
y_pred = best_model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)
macro_f1 = f1_score(y_val, y_pred, average="macro")
macro_recall = recall_score(y_val, y_pred, average="macro")

report = classification_report(
    y_val,
    y_pred,
    target_names=[
        "No DR",
        "Mild DR",
        "Moderate DR",
        "Severe DR",
        "Proliferative DR"
    ],
    zero_division=0
)

cm = confusion_matrix(y_val, y_pred)

print("\n========== VIT-B/16 + SVM VALIDATION RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1: {macro_f1 * 100:.2f}%")
print(f"Macro Recall: {macro_recall * 100:.2f}%")

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(cm)

# Save model
model_path = MODEL_DIR / "vit_b16_svm.pkl"
joblib.dump(best_model, model_path)

# Save validation report
report_path = REPORT_DIR / "validation_report.txt"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("VIT-B/16 + SVM VALIDATION RESULTS\n")
    f.write(f"Best parameters: {grid.best_params_}\n")
    f.write(f"CV Macro F1: {grid.best_score_ * 100:.2f}%\n")
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    f.write(f"Macro F1: {macro_f1 * 100:.2f}%\n")
    f.write(f"Macro Recall: {macro_recall * 100:.2f}%\n\n")
    f.write(report)
    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))

print("\nModel saved:", model_path)
print("Report saved:", report_path)
print("\nViT-B/16 + SVM training completed.")
