import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. LOAD TRAINING AND VALIDATION FEATURES
# --------------------------------------------------

train_X = np.load("results/features/train_features.npy")
validation_X = np.load("results/features/validation_features.npy")
validation_y = np.load("results/features/validation_labels.npy")

print("Training features:", train_X.shape)
print("Validation features:", validation_X.shape)

# --------------------------------------------------
# 2. LOAD THE TWO EXISTING MODELS
# --------------------------------------------------

original_model = joblib.load("results/models/svm_model.pkl")
original_scaler = joblib.load("results/models/scaler.pkl")

pca_model = joblib.load(
    "results/improvement_experiments/gamma_optimization/best_gamma_svm.pkl"
)

# --------------------------------------------------
# 3. GENERATE TRAINING DECISION SCORES
# --------------------------------------------------

print("\nGenerating training decision scores...")

train_original_scores = original_model.decision_function(
    original_scaler.transform(train_X)
)

train_pca_scores = pca_model.decision_function(train_X)

# --------------------------------------------------
# 4. GENERATE VALIDATION DECISION SCORES
# --------------------------------------------------

print("Generating validation decision scores...")

val_original_scores = original_model.decision_function(
    original_scaler.transform(validation_X)
)

val_pca_scores = pca_model.decision_function(validation_X)

# --------------------------------------------------
# 5. NORMALIZE SCORES USING TRAINING STATISTICS
# --------------------------------------------------

original_score_scaler = StandardScaler()
pca_score_scaler = StandardScaler()

original_score_scaler.fit(train_original_scores)
pca_score_scaler.fit(train_pca_scores)

train_original_normalized = original_score_scaler.transform(
    train_original_scores
)

train_pca_normalized = pca_score_scaler.transform(
    train_pca_scores
)

val_original_normalized = original_score_scaler.transform(
    val_original_scores
)

val_pca_normalized = pca_score_scaler.transform(
    val_pca_scores
)

# --------------------------------------------------
# 6. CONVERT NORMALIZED SCORES INTO SCORE DISTRIBUTIONS
# --------------------------------------------------

def softmax(scores):
    scores = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

original_scores = softmax(val_original_normalized)
pca_scores = softmax(val_pca_normalized)

# --------------------------------------------------
# 7. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(name, predictions):

    accuracy = accuracy_score(validation_y, predictions)

    macro_precision = precision_score(
        validation_y, predictions,
        average="macro", zero_division=0
    )

    macro_recall = recall_score(
        validation_y, predictions,
        average="macro", zero_division=0
    )

    macro_f1 = f1_score(
        validation_y, predictions,
        average="macro", zero_division=0
    )

    print(
        f"{name:<25}"
        f"{accuracy * 100:>10.2f}%"
        f"{macro_precision * 100:>12.2f}%"
        f"{macro_recall * 100:>12.2f}%"
        f"{macro_f1 * 100:>12.2f}%"
    )

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Macro_Precision": macro_precision,
        "Macro_Recall": macro_recall,
        "Macro_F1": macro_f1
    }

# --------------------------------------------------
# 8. COMPARE ORIGINAL, PCA AND COMBINED MODELS
# --------------------------------------------------

print("\nVALIDATION COMPARISON")
print("=" * 75)

print(
    f"{'Model':<25}"
    f"{'Accuracy':>10}"
    f"{'Precision':>12}"
    f"{'Recall':>12}"
    f"{'Macro F1':>12}"
)

results = []

original_predictions = np.argmax(original_scores, axis=1)
pca_predictions = np.argmax(pca_scores, axis=1)

results.append(evaluate("Original SVM", original_predictions))
results.append(evaluate("PCA Gamma SVM", pca_predictions))

# --------------------------------------------------
# 9. TEST DIFFERENT FUSION WEIGHTS
# --------------------------------------------------

print("\nTESTING COMBINED MODEL WEIGHTS")
print("=" * 75)

best_f1 = -1
best_recall = -1
best_accuracy = -1
best_alpha = None

fusion_results = []

for alpha in np.arange(0.0, 1.01, 0.05):

    combined_scores = (
        alpha * original_scores
        + (1 - alpha) * pca_scores
    )

    combined_predictions = np.argmax(combined_scores, axis=1)

    accuracy = accuracy_score(validation_y, combined_predictions)

    recall = recall_score(
        validation_y, combined_predictions,
        average="macro", zero_division=0
    )

    macro_f1 = f1_score(
        validation_y, combined_predictions,
        average="macro", zero_division=0
    )

    fusion_results.append({
        "Original_Weight": alpha,
        "PCA_Weight": 1 - alpha,
        "Accuracy": accuracy,
        "Macro_Recall": recall,
        "Macro_F1": macro_f1
    })

    print(
        f"Original: {alpha:.2f} | "
        f"PCA: {1-alpha:.2f} | "
        f"Accuracy: {accuracy*100:.2f}% | "
        f"Recall: {recall*100:.2f}% | "
        f"Macro F1: {macro_f1*100:.2f}%"
    )

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_alpha = alpha

    if recall > best_recall:
        best_recall = recall

    if accuracy > best_accuracy:
        best_accuracy = accuracy

# --------------------------------------------------
# 10. SAVE VALIDATION RESULTS
# --------------------------------------------------

output_dir = "results/improvement_experiments/combined_model"
os.makedirs(output_dir, exist_ok=True)

fusion_df = pd.DataFrame(fusion_results)

fusion_df.to_csv(
    os.path.join(output_dir, "fusion_validation_results.csv"),
    index=False
)

# --------------------------------------------------
# 11. DISPLAY BEST VALIDATION RESULT
# --------------------------------------------------

print("\nBEST VALIDATION FUSION RESULT")
print("=" * 50)

print("Best original model weight:", best_alpha)
print("Best PCA model weight:", 1 - best_alpha)
print("Best Macro F1:", round(best_f1 * 100, 2), "%")
print("Highest Macro Recall:", round(best_recall * 100, 2), "%")
print("Highest Accuracy:", round(best_accuracy * 100, 2), "%")

# --------------------------------------------------
# 12. SAVE COMBINED MODEL CONFIGURATION
# --------------------------------------------------

combined_bundle = {
    "original_model": original_model,
    "original_scaler": original_scaler,
    "pca_model": pca_model,
    "original_score_scaler": original_score_scaler,
    "pca_score_scaler": pca_score_scaler,
    "original_weight": best_alpha,
    "pca_weight": 1 - best_alpha,
    "classes": original_model.classes_,
    "method": "Normalized decision-score fusion"
}

joblib.dump(
    combined_bundle,
    os.path.join(output_dir, "combined_model_bundle.pkl")
)

print("\nSaved validation fusion results:")
print(os.path.join(output_dir, "fusion_validation_results.csv"))

print("\nSaved combined model configuration:")
print(os.path.join(output_dir, "combined_model_bundle.pkl"))

print("\nCombined-model experiment completed.")
