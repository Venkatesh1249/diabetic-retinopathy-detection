import numpy as np
import joblib
from sklearn.metrics import accuracy_score, recall_score, f1_score

X = np.load("results/features/validation_features.npy")
y = np.load("results/features/validation_labels.npy")

original = joblib.load("results/models/svm_model.pkl")
scaler = joblib.load("results/models/scaler.pkl")

pca = joblib.load(
    "results/improvement_experiments/gamma_optimization/best_gamma_svm.pkl"
)

original_X = scaler.transform(X)

original_predict = original.predict(original_X)
pca_predict = pca.predict(X)

original_scores = original.decision_function(original_X)
pca_scores = pca.decision_function(X)

print("\nORIGINAL SVM")
print("Accuracy:", accuracy_score(y, original_predict) * 100)
print("Macro Recall:", recall_score(y, original_predict, average="macro") * 100)
print("Macro F1:", f1_score(y, original_predict, average="macro") * 100)
print("Decision score argmax matches predict:",
      np.mean(np.argmax(original_scores, axis=1) == original_predict) * 100)

print("\nPCA GAMMA SVM")
print("Accuracy:", accuracy_score(y, pca_predict) * 100)
print("Macro Recall:", recall_score(y, pca_predict, average="macro") * 100)
print("Macro F1:", f1_score(y, pca_predict, average="macro") * 100)
print("Decision score argmax matches predict:",
      np.mean(np.argmax(pca_scores, axis=1) == pca_predict) * 100)
