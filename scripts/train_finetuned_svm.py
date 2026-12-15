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

# Load fine-tuned features
DATA_DIR = Path("results/improvement_experiments/fine_tuned_features")

X_train = np.load(DATA_DIR / "train_features.npy")
y_train = np.load(DATA_DIR / "train_labels.npy")

X_val = np.load(DATA_DIR / "validation_features.npy")
y_val = np.load(DATA_DIR / "validation_labels.npy")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

# Create SVM pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

# Test different SVM settings
parameters = {
    "svm__kernel": ["rbf"],
    "svm__C": [1, 10, 100],
    "svm__gamma": ["scale", "auto"],
    "svm__class_weight": [None]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameters,
    scoring={
        "accuracy": "accuracy",
        "macro_f1": "f1_macro"
    },
    refit="accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=2
)

print("\nStarting new SVM optimization...")

search.fit(X_train, y_train)

best_model = search.best_estimator_

# Validation evaluation
predictions = best_model.predict(X_val)

accuracy = accuracy_score(y_val, predictions) * 100
macro_f1 = f1_score(y_val, predictions, average="macro") * 100

print("\nBest SVM parameters:")
print(search.best_params_)

print("\nBest cross-validation accuracy:")
print(f"{search.best_score_ * 100:.2f}%")

print(f"\nValidation Accuracy: {accuracy:.2f}%")
print(f"Validation Macro F1: {macro_f1:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

# Save new model separately
SAVE_DIR = Path("results/improvement_experiments/fine_tuned_svm")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    best_model,
    SAVE_DIR / "fine_tuned_svm_pipeline.pkl"
)

print("\nNew SVM model saved successfully!")
print("Location:", SAVE_DIR)
