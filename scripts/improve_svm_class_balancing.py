
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_DIR = BASE_DIR / "results" / "features"

OUTPUT_DIR = BASE_DIR / "results" / "improvement_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load existing ResNet50 features
X_train = np.load(FEATURE_DIR / "train_features.npy")
y_train = np.load(FEATURE_DIR / "train_labels.npy")

X_val = np.load(FEATURE_DIR / "validation_features.npy")
y_val = np.load(FEATURE_DIR / "validation_labels.npy")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

# StandardScaler + SVM pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

# Try different SVM settings
parameter_grid = [
    {
        "svm__kernel": ["rbf"],
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": ["scale", "auto"],
        "svm__class_weight": [None, "balanced"]
    },
    {
        "svm__kernel": ["linear"],
        "svm__C": [0.1, 1, 10, 100],
        "svm__class_weight": [None, "balanced"]
    }
]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Search using training data only
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grid,
    scoring={
        "accuracy": "accuracy",
        "macro_f1": "f1_macro"
    },
    refit="accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

print("\nStarting SVM optimization...")

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

# Evaluate on validation data
y_pred = best_model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)
macro_f1 = f1_score(y_val, y_pred, average="macro")

print("\nBest parameters:")
print(grid_search.best_params_)

print("\nBest cross-validation accuracy:")
print(grid_search.best_score_)

print("\nValidation accuracy:", round(accuracy * 100, 2), "%")
print("Validation Macro F1:", round(macro_f1 * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# Save separately - original model is not overwritten
model_path = OUTPUT_DIR / "improved_svm_pipeline.pkl"
joblib.dump(best_model, model_path)

print("\nImproved experiment saved at:")
print(model_path)

print("\nOriginal svm_model.pkl and scaler.pkl are unchanged.")
