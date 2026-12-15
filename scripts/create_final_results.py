import pandas as pd

data = {
    "Model": [
        "ResNet50 + SVM (Proposed)",
        "ResNet50 + MLP",
        "ResNet50 + Logistic Regression",
        "ResNet50 + KNN",
        "ResNet50 + Random Forest"
    ],
    "Accuracy (%)": [80.80, 78.52, 74.90, 75.10, 76.24],
    "Macro Precision (%)": [66.65, 60.89, 53.44, 60.74, 62.51],
    "Macro Recall (%)": [59.88, 59.21, 54.42, 44.82, 42.69],
    "Macro F1 (%)": [61.55, 58.09, 53.85, 45.52, 41.14],
    "Macro AUC": [0.8934, 0.9125, 0.8704, 0.8054, 0.9064],
    "Weighted AUC": [0.9332, 0.9463, 0.9246, 0.8939, 0.9382]
}

df = pd.DataFrame(data)

output = "results/model_comparison/final_performance_comparison.csv"
df.to_csv(output, index=False)

print(df.to_string(index=False))
print("\nFinal performance table saved successfully:")
print(output)
