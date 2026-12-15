import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import roc_curve, auc

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_DIR = os.path.join(BASE_DIR, "results", "features")
MODEL_DIR = os.path.join(BASE_DIR, "results", "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "results", "model_comparison")

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_LABELS = [0, 1, 2, 3, 4]

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

# --------------------------------------------------
# 2. LOAD FEATURES
# --------------------------------------------------

print("\nLoading ResNet50 features...")

X_train = np.load(os.path.join(FEATURE_DIR, "train_features.npy"))
y_train = np.load(os.path.join(FEATURE_DIR, "train_labels.npy"))

X_test = np.load(os.path.join(FEATURE_DIR, "test_features.npy"))
y_test = np.load(os.path.join(FEATURE_DIR, "test_labels.npy"))

print("Training:", X_train.shape)
print("Testing:", X_test.shape)

# Convert actual labels into five binary class columns
y_test_binary = label_binarize(
    y_test,
    classes=CLASS_LABELS
)

# --------------------------------------------------
# 3. LOAD ORIGINAL SVM
# --------------------------------------------------

print("\nLoading original SVM...")

svm_scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)

svm_model = joblib.load(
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
# 5. GET MODEL SCORES
# --------------------------------------------------

def get_model_scores(model, X):

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)

    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)

    else:
        raise ValueError(
            "Model does not support probability or decision scores."
        )

    model_classes = np.asarray(model.classes_)

    # Reorder score columns to match labels 0,1,2,3,4
    column_order = [
        list(model_classes).index(label)
        for label in CLASS_LABELS
    ]

    scores = np.asarray(scores)

    if scores.ndim != 2 or scores.shape[1] != len(CLASS_LABELS):
        raise ValueError(
            "Expected five score columns. Received: "
            + str(scores.shape)
        )

    return scores[:, column_order]


# --------------------------------------------------
# 6. GENERATE ROC CURVES
# --------------------------------------------------

all_results = []
combined_curves = {}

def evaluate_roc(name, scores):

    print("\nGenerating ROC curve for:", name)

    mean_fpr = np.linspace(0, 1, 500)
    class_aucs = []
    interpolated_tprs = []

    plt.figure(figsize=(10, 7))

    for i, class_name in enumerate(CLASS_NAMES):

        fpr, tpr, thresholds = roc_curve(
            y_test_binary[:, i],
            scores[:, i]
        )

        class_auc = auc(fpr, tpr)
        class_aucs.append(class_auc)

        interpolated_tpr = np.interp(
            mean_fpr, fpr, tpr
        )

        interpolated_tpr[0] = 0.0
        interpolated_tprs.append(interpolated_tpr)

        plt.plot(
            fpr,
            tpr,
            linewidth=1.8,
            label=f"{class_name} (AUC = {class_auc:.3f})"
        )

        print(
            class_name,
            "AUC:",
            round(class_auc, 4)
        )

    # Macro-average ROC curve
    mean_tpr = np.mean(interpolated_tprs, axis=0)
    mean_tpr[-1] = 1.0

    macro_auc = float(np.mean(class_aucs))

    plt.plot(
        mean_fpr,
        mean_tpr,
        color="black",
        linestyle="--",
        linewidth=3,
        label=f"Macro Average (AUC = {macro_auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle=":",
        linewidth=2,
        label="Random Classifier"
    )

    plt.title(name + " - Multiclass ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    safe_name = (
        name.replace(" ", "_")
        .replace("+", "plus")
    )

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            safe_name + "_ROC_AUC.png"
        ),
        dpi=300
    )

    plt.close()

    # Weighted AUC using actual test class supports
    class_supports = np.sum(y_test_binary, axis=0)

    weighted_auc = np.average(
        class_aucs,
        weights=class_supports
    )

    combined_curves[name] = (
        mean_fpr,
        mean_tpr,
        macro_auc
    )

    result = {
        "Model": name,
        "No DR AUC": round(class_aucs[0], 4),
        "Mild AUC": round(class_aucs[1], 4),
        "Moderate AUC": round(class_aucs[2], 4),
        "Severe AUC": round(class_aucs[3], 4),
        "Proliferative DR AUC": round(class_aucs[4], 4),
        "Macro AUC": round(macro_auc, 4),
        "Weighted AUC": round(weighted_auc, 4)
    }

    all_results.append(result)

    print("Macro AUC:", round(macro_auc, 4))
    print("Weighted AUC:", round(weighted_auc, 4))


# --------------------------------------------------
# 7. EVALUATE PROPOSED SVM
# --------------------------------------------------

print("\nEvaluating ResNet50 + SVM...")

X_test_scaled = svm_scaler.transform(X_test)

svm_scores = get_model_scores(
    svm_model,
    X_test_scaled
)

evaluate_roc(
    "ResNet50 + SVM Proposed",
    svm_scores
)

# --------------------------------------------------
# 8. TRAIN AND EVALUATE OTHER CLASSIFIERS
# --------------------------------------------------

for name, model in models.items():

    print("\nTraining ResNet50 +", name)

    model.fit(X_train, y_train)

    scores = get_model_scores(
        model,
        X_test
    )

    evaluate_roc(
        "ResNet50 + " + name,
        scores
    )

# --------------------------------------------------
# 9. SAVE COMBINED MACRO ROC GRAPH
# --------------------------------------------------

plt.figure(figsize=(11, 8))

for name, (mean_fpr, mean_tpr, macro_auc) in combined_curves.items():

    plt.plot(
        mean_fpr,
        mean_tpr,
        linewidth=2,
        label=f"{name} (Macro AUC = {macro_auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle=":",
    linewidth=2,
    label="Random Classifier"
)

plt.title("Macro-Average ROC Comparison - All Classifiers")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "combined_macro_ROC_comparison.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. SAVE AUC RESULTS TABLE
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="Macro AUC",
    ascending=False
)

csv_path = os.path.join(
    OUTPUT_DIR,
    "roc_auc_comparison.csv"
)

results_df.to_csv(csv_path, index=False)

print("\n========== FINAL ROC-AUC COMPARISON ==========")
print(results_df.to_string(index=False))

# --------------------------------------------------
# 11. SAVE MACRO AUC BAR GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["Macro AUC"]
)

plt.title("Macro-Average AUC Comparison")
plt.xlabel("Classification Models")
plt.ylabel("Macro AUC")
plt.ylim(0, 1)

plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "macro_AUC_comparison.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 12. FINAL OUTPUT
# --------------------------------------------------

print("\nROC-AUC EVALUATION COMPLETED!")

print("\nSaved files in:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    if "ROC" in filename or "AUC" in filename or filename == "roc_auc_comparison.csv":
        print("-", filename)

