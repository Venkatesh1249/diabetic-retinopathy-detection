import pandas as pd
from pathlib import Path

output = Path("results/model_comparison")
output.mkdir(parents=True, exist_ok=True)

models = {
    "ResNet50 + SVM": {
        "Accuracy": 78.52,
        "Macro F1": 59.22,
        "Macro Recall": 57.57
    },
    "ViT-B/16 + SVM": {
        "Accuracy": 80.99,
        "Macro F1": 62.36,
        "Macro Recall": 60.01
    }
}

df = pd.DataFrame(models).T
df.index.name = "Model"
df.to_csv(output / "resnet50_vs_vit_validation.csv")

print("\n========== VALIDATION COMPARISON ==========")
print(df.round(2).to_string())

print("\n========== BETTER MODEL BY METRIC ==========")
for metric in df.columns:
    print(f"{metric}: {df[metric].idxmax()} ({df[metric].max():.2f}%)")

print("\nComparison saved to:")
print(output / "resnet50_vs_vit_validation.csv")
