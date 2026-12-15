import numpy as np
import joblib
from pathlib import Path

X = np.load("results/features/validation_features.npy")
y = np.load("results/features/validation_labels.npy")

original_path = "results/models/svm_model.pkl"
scaler_path = "results/models/scaler.pkl"
pca_path = "results/improvement_experiments/gamma_optimization/best_gamma_svm.pkl"

print("Loading saved models...")

original_model = joblib.load(original_path)
original_scaler = joblib.load(scaler_path)
pca_model = joblib.load(pca_path)

print("\nValidation data:", X.shape)
print("Validation labels:", y.shape)

print("\nChecking Original SVM...")
original_scaled = original_scaler.transform(X)
original_scores = original_model.decision_function(original_scaled)

print("Original score shape:", original_scores.shape)
print("Original classes:", original_model.classes_)

print("\nChecking PCA Gamma SVM...")
pca_scores = pca_model.decision_function(X)

print("PCA score shape:", pca_scores.shape)
print("PCA classes:", pca_model.classes_)

print("\nChecking score values...")
print("Original scores finite:", np.isfinite(original_scores).all())
print("PCA scores finite:", np.isfinite(pca_scores).all())

print("\nDiagnostic completed.")
