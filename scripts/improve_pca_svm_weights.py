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
SAVE_DIR = ROOT / "results" / "improvement_experiments" / "pca_svm_weights"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

X_train = np.load(FEATURE_DIR / "train_features.npy")
y_train = np.load(FEATURE_DIR / "train_labels.npy")
X_val = np.load(FEATURE_DIR / "validation_features.npy")
y_val = np.load(FEATURE_DIR / "validation_labels.npy")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=256, random_state=42)),
    ("svm", SVC(kernel="rbf", gamma="scale"))
])

class_weights = [
    None,
    "balanced",
    {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.5, 4: 1.5},
    {0: 1.0, 1: 1.0, 2: 1.0, 3: 2.0, 4: 2.0},
    {0: 1.0, 1: 1.1, 2: 1.0, 3: 1.5, 4: 1.7}
]

param_grid = {
    "svm__C": [0.5, 1, 2],
    "svm__class_weight": class_weights
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

search = GridSearchCV(
    pipeline,
    param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    refit=True
)

print("\nStarting PCA + SVM class-weight optimization...")
search.fit(X_train, y_train)

print("\nBest parameters:")
print(search.best_params_)
print("\nBest CV Macro F1:", round(search.best_score_ * 100, 2), "%")

best_model = search.best_estimator_
y_pred = best_model.predict(X_val)

print("\nVALIDATION RESULTS")
print("Accuracy:", round(accuracy_score(y_val, y_pred) * 100, 2), "%")
print("Macro F1:", round(f1_score(y_val, y_pred, average="macro") * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

model_path = SAVE_DIR / "pca_svm_weights_pipeline.pkl"
joblib.dump(best_model, model_path)
print("\nModel saved successfully:", model_path)
