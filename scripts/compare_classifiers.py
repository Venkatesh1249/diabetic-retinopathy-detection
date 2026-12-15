import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_DIR = os.path.join(BASE_DIR, "results", "features")
MODEL_DIR = os.path.join(BASE_DIR, "results", "models")

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "model_comparison")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

# --------------------------------------------------
# 2. LOAD RESNET50 FEATURES
# --------------------------------------------------

print("\nLoading ResNet50 features...")

X_train = np.load(os.path.join(FEATURE_DIR, "train_features.npy"))
y_train = np.load(os.path.join(FEATURE_DIR, "train_labels.npy"))

X_val = np.load(os.path.join(FEATURE_DIR, "validation_features.npy"))
y_val = np.load(os.path.join(FEATURE_DIR, "validation_labels.npy"))

X_test = np.load(os.path.join(FEATURE_DIR, "test_features.npy"))
y_test = np.load(os.path.join(FEATURE_DIR, "test_labels.npy"))

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Testing features:", X_test.shape)

# --------------------------------------------------
# 3. LOAD ORIGINAL PROPOSED SVM
# --------------------------------------------------

print("\nLoading original SVM model...")

original_scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)

original_svm = joblib.load(
    os.path.join(MODEL_DIR, "svm_model.pkl")
)

# --------------------------------------------------
# 4. DEFINE OTHER CLASSIFIERS
# --------------------------------------------------

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(
            n_neighbors=5,
            weights="distance"
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "MLP": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=300,
            early_stopping=True,
            random_state=42
        ))
    ])
}

# --------------------------------------------------
# 5. EVALUATION STORAGE
# --------------------------------------------------

results = []
confusion_matrices = {}
classification_reports = {}

def evaluate_model(name, predictions):

    accuracy = accuracy_score(
        y_test, predictions
    ) * 100

    precision = precision_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    ) * 100

    recall = recall_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    ) * 100

    macro_f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    ) * 100

    weighted_f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    ) * 100

    results.append({
        "Model": name,
        "Accuracy (%)": round(accuracy, 2),
        "Macro Precision (%)": round(precision, 2),
        "Macro Recall (%)": round(recall, 2),
        "Macro F1 (%)": round(macro_f1, 2),
        "Weighted F1 (%)": round(weighted_f1, 2)
    })

    cm = confusion_matrix(
        y_test, predictions,
        labels=[0, 1, 2, 3, 4]
    )

    confusion_matrices[name] = cm

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2, 3, 4],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    classification_reports[name] = report

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print("Accuracy:", round(accuracy, 2), "%")
    print("Macro F1:", round(macro_f1, 2), "%")
    print("\nClassification Report:\n", report)
    print("Confusion Matrix:\n", cm)


# --------------------------------------------------
# 6. EVALUATE PROPOSED SVM
# --------------------------------------------------

print("\nEvaluating proposed ResNet50 + SVM...")

X_test_scaled = original_scaler.transform(X_test)

svm_predictions = original_svm.predict(X_test_scaled)

evaluate_model(
    "ResNet50 + SVM (Proposed)",
    svm_predictions
)

# --------------------------------------------------
# 7. TRAIN AND EVALUATE OTHER CLASSIFIERS
# --------------------------------------------------

for name, model in models.items():

    print("\nTraining ResNet50 +", name)

    model.fit(X_train, y_train)

    validation_predictions = model.predict(X_val)

    val_accuracy = accuracy_score(
        y_val, validation_predictions
    ) * 100

    print(
        "Validation Accuracy:",
        round(val_accuracy, 2), "%"
    )

    test_predictions = model.predict(X_test)

    evaluate_model(
        "ResNet50 + " + name,
        test_predictions
    )

# --------------------------------------------------
# 8. SAVE RESULTS TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1 (%)",
    ascending=False
)

csv_path = os.path.join(
    OUTPUT_DIR,
    "classifier_comparison.csv"
)

results_df.to_csv(csv_path, index=False)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

# --------------------------------------------------
# 9. SAVE ACCURACY COMPARISON GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["Accuracy (%)"]
)

plt.title("ResNet50 Classifier Accuracy Comparison")
plt.xlabel("Classification Models")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)

plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_comparison.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. SAVE MACRO F1 COMPARISON GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["Macro F1 (%)"]
)

plt.title("ResNet50 Classifier Macro F1 Comparison")
plt.xlabel("Classification Models")
plt.ylabel("Macro F1-score (%)")
plt.ylim(0, 100)

plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "macro_f1_comparison.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 11. SAVE INDIVIDUAL CONFUSION MATRICES
# --------------------------------------------------

for name, cm in confusion_matrices.items():

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    safe_name = name.replace(" ", "_").replace("+", "plus")
    safe_name = safe_name.replace("(", "").replace(")", "")

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            safe_name + "_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 12. COMBINED CONFUSION MATRIX COMPARISON
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(20, 12)
)

axes = axes.flatten()

for i, (name, cm) in enumerate(confusion_matrices.items()):

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axes[i],
        cbar=False
    )

    axes[i].set_title(name)
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")

    axes[i].tick_params(axis="x", rotation=45)
    axes[i].tick_params(axis="y", rotation=0)

axes[5].axis("off")

plt.suptitle(
    "Confusion Matrix Comparison - ResNet50 Classifiers",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "combined_confusion_matrices.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 13. SAVE CLASSIFICATION REPORTS
# --------------------------------------------------

report_path = os.path.join(
    OUTPUT_DIR,
    "classification_reports.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    for name, report in classification_reports.items():

        file.write("\n" + "=" * 55 + "\n")
        file.write(name + "\n")
        file.write("=" * 55 + "\n")
        file.write(report + "\n")

# --------------------------------------------------
# 14. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 55)
print("ALL COMPARISON RESULTS GENERATED SUCCESSFULLY!")
print("=" * 55)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)

