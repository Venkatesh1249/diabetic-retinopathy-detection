import os
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, f1_score

# 1. Project paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(PROJECT_DIR, "results", "features")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "results", "improved_svm")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Load training and validation features
X_train = np.load(os.path.join(FEATURE_DIR, "train_features.npy"))
y_train = np.load(os.path.join(FEATURE_DIR, "train_labels.npy"))

X_val = np.load(os.path.join(FEATURE_DIR, "validation_features.npy"))
y_val = np.load(os.path.join(FEATURE_DIR, "validation_labels.npy"))

print("Training:", X_train.shape)
print("Validation:", X_val.shape)

# 3. Create preprocessing and SVM pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("selector", SelectKBest(score_func=f_classif)),
    ("svm", SVC())
])

# 4. Define SVM configurations
param_grid = [
    {
        "selector__k": [1024, 2048],
        "svm__kernel": ["rbf"],
        "svm__C": [0.1, 1, 10],
        "svm__gamma": ["scale", 0.001],
        "svm__class_weight": [None, "balanced"]
    },
    {
        "selector__k": [1024, 2048],
        "svm__kernel": ["linear"],
        "svm__C": [0.1, 1, 10],
        "svm__class_weight": [None, "balanced"]
    }
]

# 5. Cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=1,
    verbose=2,
    refit=True
)

# 6. Train and search
print("\nStarting SVM optimization...")
search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBest parameters:")
print(search.best_params_)

print("\nBest cross-validation accuracy:",
      round(search.best_score_ * 100, 2), "%")

# 7. Validation evaluation
val_predictions = best_model.predict(X_val)

val_accuracy = accuracy_score(y_val, val_predictions)
val_macro_f1 = f1_score(y_val, val_predictions, average="macro")

print("\nValidation accuracy:",
      round(val_accuracy * 100, 2), "%")

print("Validation macro F1:",
      round(val_macro_f1 * 100, 2), "%")

print("\nValidation classification report:")
print(classification_report(
    y_val,
    val_predictions,
    zero_division=0
))

# 8. Save the improved model separately
model_path = os.path.join(
    OUTPUT_DIR,
    "best_resnet50_svm_v2.pkl"
)

joblib.dump(best_model, model_path)

pd.DataFrame(search.cv_results_).to_csv(
    os.path.join(OUTPUT_DIR, "svm_tuning_results.csv"),
    index=False
)

print("\nOptimization completed!")
print("Improved model:", model_path)
