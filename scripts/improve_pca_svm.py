import numpy as np
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load original ResNet50 features
X_train = np.load("results/features/train_features.npy")
y_train = np.load("results/features/train_labels.npy")

X_val = np.load("results/features/validation_features.npy")
y_val = np.load("results/features/validation_labels.npy")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

# Create pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(random_state=42)),
    ("svm", SVC(kernel="rbf"))
])

# Hyperparameter combinations
parameters = {
    "pca__n_components": [256, 512, 1024],
    "svm__C": [1, 10],
    "svm__gamma": ["scale"],
    "svm__class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    pipeline,
    parameters,
    scoring={
        "accuracy": "accuracy",
        "macro_f1": "f1_macro"
    },
    refit="macro_f1",
    cv=cv,
    n_jobs=-1,
    verbose=2
)

print("\nStarting PCA + SVM optimization...")

search.fit(X_train, y_train)

best_model = search.best_estimator_

# Validation predictions
predictions = best_model.predict(X_val)

accuracy = accuracy_score(y_val, predictions) * 100
macro_f1 = f1_score(
    y_val, predictions, average="macro"
) * 100

print("\nBest parameters:")
print(search.best_params_)

print(
    "\nBest cross-validation Macro F1:",
    f"{search.best_score_ * 100:.2f}%"
)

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

# Save separately
save_dir = Path("results/improvement_experiments/pca_svm")
save_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(
    best_model,
    save_dir / "pca_svm_pipeline.pkl"
)

print("\nPCA + SVM model saved successfully!")
print("Location:", save_dir)
