import numpy as np
import pandas as pd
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

# Load training and validation features
train_X = np.load("results/features/train_features.npy")
train_y = np.load("results/features/train_labels.npy")

val_X = np.load("results/features/validation_features.npy")
val_y = np.load("results/features/validation_labels.npy")

print("Training features:", train_X.shape)
print("Validation features:", val_X.shape)

# Create the pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=256)),
    ("svm", SVC(
        kernel="rbf",
        gamma=0.0005,
        class_weight="balanced"
    ))
])

# Test different C values
param_grid = {
    "svm__C": [0.1, 0.5, 1, 2, 5, 10]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

print("\nStarting SVM C-Value Optimization...")

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    refit=True
)

grid.fit(train_X, train_y)

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest Cross-Validation Macro F1:")
print(round(grid.best_score_ * 100, 2), "%")

# Evaluate using validation data
best_model = grid.best_estimator_
val_predictions = best_model.predict(val_X)

accuracy = accuracy_score(val_y, val_predictions)
macro_f1 = f1_score(
    val_y,
    val_predictions,
    average="macro"
)

print("\nValidation Accuracy:")
print(round(accuracy * 100, 2), "%")

print("\nValidation Macro F1:")
print(round(macro_f1 * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    val_y,
    val_predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(val_y, val_predictions))

# Save the best model and CV results
output_dir = Path(
    "results/improvement_experiments/c_value_optimization"
)
output_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(
    best_model,
    output_dir / "best_c_value_svm.pkl"
)

pd.DataFrame(grid.cv_results_).to_csv(
    output_dir / "c_value_cv_results.csv",
    index=False
)

print("\nModel saved successfully!")
print("Model location:", output_dir / "best_c_value_svm.pkl")
print("CV results:", output_dir / "c_value_cv_results.csv")
