import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score,
    precision_recall_fscore_support,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize

BASE = "results/vit_b16"
REPORTS = os.path.join(BASE, "reports")
FEATURES = os.path.join(BASE, "features")
MODELS = os.path.join(BASE, "models")
OUT = os.path.join(BASE, "visualizations")
os.makedirs(OUT, exist_ok=True)

classes = [
    "No DR", "Mild DR", "Moderate DR",
    "Severe DR", "Proliferative DR"
]

# Load actual test predictions
df = pd.read_csv(
    os.path.join(REPORTS, "final_test_predictions.csv")
)

y_true = df["Actual_Label"].astype(int).to_numpy()
y_pred = df["Predicted_Label"].astype(int).to_numpy()

print("Test predictions loaded:", len(y_true))

# 1. Confusion Matrix
cm = confusion_matrix(y_true, y_pred, labels=np.arange(5))

plt.figure(figsize=(10, 7))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=classes, yticklabels=classes
)
plt.title("ViT-B/16 + SVM - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "01_confusion_matrix.png"), dpi=300)
plt.close()

# 2. Normalized Confusion Matrix
row_sum = cm.sum(axis=1, keepdims=True)
cm_norm = np.divide(
    cm, row_sum,
    out=np.zeros_like(cm, dtype=float),
    where=row_sum != 0
)

plt.figure(figsize=(10, 7))
sns.heatmap(
    cm_norm, annot=True, fmt=".2f", cmap="Greens",
    xticklabels=classes, yticklabels=classes,
    vmin=0, vmax=1
)
plt.title("ViT-B/16 + SVM - Normalized Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "02_normalized_confusion_matrix.png"), dpi=300)
plt.close()

# 3. Per-Class Precision, Recall and F1
precision, recall, f1, support = precision_recall_fscore_support(
    y_true, y_pred, labels=np.arange(5), zero_division=0
)

metrics_df = pd.DataFrame({
    "Class": classes,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1
})

metrics_df.set_index("Class").plot(
    kind="bar", figsize=(11, 6), ylim=(0, 1),
    title="ViT-B/16 + SVM - Per-Class Performance"
)
plt.ylabel("Score")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "03_per_class_metrics.png"), dpi=300)
plt.close()

# 4. Overall Performance Metrics
overall = {
    "Accuracy": accuracy_score(y_true, y_pred),
    "Macro Precision": precision_score(
        y_true, y_pred, average="macro", zero_division=0
    ),
    "Macro Recall": recall_score(
        y_true, y_pred, average="macro", zero_division=0
    ),
    "Macro F1": f1_score(
        y_true, y_pred, average="macro", zero_division=0
    ),
    "Weighted F1": f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
}

plt.figure(figsize=(10, 6))
bars = plt.bar(overall.keys(), overall.values())
plt.ylim(0, 1.08)
plt.ylabel("Score")
plt.title("ViT-B/16 + SVM - Overall Test Performance")

for bar, value in zip(bars, overall.values()):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        value + 0.015,
        f"{value:.2%}",
        ha="center"
    )

plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "04_overall_metrics.png"), dpi=300)
plt.close()

# 5. Test Class Distribution
plt.figure(figsize=(10, 6))
plt.bar(classes, support)
plt.title("ViT-B/16 + SVM - Test Class Distribution")
plt.ylabel("Number of Images")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "05_class_distribution.png"), dpi=300)
plt.close()

# Save metric tables
metrics_df.to_csv(
    os.path.join(OUT, "per_class_metrics.csv"), index=False
)
pd.DataFrame(
    list(overall.items()),
    columns=["Metric", "Score"]
).to_csv(
    os.path.join(OUT, "overall_metrics.csv"), index=False
)

# 6 and 7. ROC Curves using SVM decision scores
model_path = os.path.join(MODELS, "vit_b16_svm.pkl")
feature_path = os.path.join(FEATURES, "test_features.npy")
label_path = os.path.join(FEATURES, "test_labels.npy")

if all(os.path.exists(p) for p in [
    model_path, feature_path, label_path
]):
    model = joblib.load(model_path)
    X_test = np.load(feature_path)
    y_roc = np.load(label_path).astype(int)

    scores = model.decision_function(X_test)
    y_bin = label_binarize(y_roc, classes=np.arange(5))

    # Individual class ROC curves
    plt.figure(figsize=(10, 8))

    for i in range(5):
        fpr, tpr, _ = roc_curve(y_bin[:, i], scores[:, i])
        class_auc = auc(fpr, tpr)
        plt.plot(
            fpr, tpr,
            label=f"{classes[i]} (AUC = {class_auc:.3f})"
        )

    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ViT-B/16 + SVM - Multiclass ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUT, "06_multiclass_roc_curve.png"),
        dpi=300
    )
    plt.close()

    # Macro average ROC curve
    all_fpr = np.unique(np.concatenate([
        roc_curve(y_bin[:, i], scores[:, i])[0]
        for i in range(5)
    ]))

    mean_tpr = np.zeros_like(all_fpr)

    for i in range(5):
        fpr, tpr, _ = roc_curve(y_bin[:, i], scores[:, i])
        mean_tpr += np.interp(all_fpr, fpr, tpr)

    mean_tpr /= 5
    macro_auc = auc(all_fpr, mean_tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(
        all_fpr, mean_tpr,
        label=f"Macro Average ROC (AUC = {macro_auc:.3f})"
    )
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ViT-B/16 + SVM - Macro Average ROC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUT, "07_macro_roc_curve.png"),
        dpi=300
    )
    plt.close()

    print("ROC curves generated successfully.")

else:
    print("ROC curves skipped: required model/features not found.")
    for p in [model_path, feature_path, label_path]:
        print(p, "EXISTS:", os.path.exists(p))

print("\nALL AVAILABLE VISUALIZATIONS COMPLETED!")
print("Output folder:", OUT)

for file in sorted(os.listdir(OUT)):
    print(file)
