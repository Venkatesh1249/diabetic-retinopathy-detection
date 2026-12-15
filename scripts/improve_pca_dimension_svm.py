import numpy as np
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = ROOT / "results" / "features"
SAVE_DIR = ROOT / "results" / "improvement_experiments" / "pca_dimension"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Load training and validation features
X_train = np.load(FEATURE_DIR / "train_features.npy")
y_train = np.load(FEATURE_DIR / "train_labels.npy")
X_val = np.load(FEATURE_DIR / "validation_features.npy")
y_val = np.load(FEATURE_DIR / "validation_labels.npy")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

# StandardScaler + PCA + SVM
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(random_state=42)),
    ("svm", SVC(kernel="rbf", gamma="scale"))
])

# Test different PCA dimensions and SVM settings
param_grid = {
    "pca__n_components": [128, 192, 256, 320, 384],
    "svm__C": [0.5, 1, 2, 5],
    "svm__class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    pipeline,
    param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    refit=True
)

print("\nStarting PCA dimension optimization...")
search.fit(X_train, y_train)

print("\nBest parameters:")
print(search.best_params_)

print("\nBest cross-validation Macro F1:")
print(round(search.best_score_ * 100, 2), "%")

# Validation evaluation
best_model = search.best_estimator_
y_pred = best_model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)
macro_f1 = f1_score(y_val, y_pred, average="macro")

print("\nVALIDATION RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1 * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# Save separately
model_path = SAVE_DIR / "best_pca_dimension_svm.pkl"
joblib.dump(best_model, model_path)

print("\nModel saved successfully:")
print(model_path)

# Save all parameter results for comparison
import pandas as pd

results = pd.DataFrame(search.cv_results_)
results.to_csv(SAVE_DIR / "pca_dimension_cv_results.csv", index=False)

print("\nCV comparison saved successfully.")
