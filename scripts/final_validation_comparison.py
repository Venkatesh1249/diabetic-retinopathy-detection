import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Create output folder
output_dir = Path("results/model_comparison")
output_dir.mkdir(parents=True, exist_ok=True)

# Validation performance of each model
data = {
    "Model": [
        "Original ResNet50 + SVM",
        "PCA 256 + SVM",
        "PCA 128 + SVM",
        "PCA 256 + SVM (Gamma 0.0005)"
    ],
    "Accuracy": [78.52, 79.28, 77.19, 79.28],
    "Macro F1": [59.22, 61.90, 62.40, 62.55]
}

df = pd.DataFrame(data)

# Print comparison table
print("\nFINAL VALIDATION MODEL COMPARISON")
print(df.to_string(index=False))

# Save CSV
csv_path = output_dir / "validation_model_comparison.csv"
df.to_csv(csv_path, index=False)

# Accuracy comparison
plt.figure(figsize=(11, 6))
plt.bar(df["Model"], df["Accuracy"])
plt.title("Validation Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.xlabel("Models")
plt.ylim(0, 100)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(output_dir / "validation_accuracy_comparison.png", dpi=300)
plt.close()

# Macro F1 comparison
plt.figure(figsize=(11, 6))
plt.bar(df["Model"], df["Macro F1"])
plt.title("Validation Macro F1 Comparison")
plt.ylabel("Macro F1 (%)")
plt.xlabel("Models")
plt.ylim(0, 100)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(output_dir / "validation_macro_f1_comparison.png", dpi=300)
plt.close()

print("\nFiles saved successfully:")
print(csv_path)
print(output_dir / "validation_accuracy_comparison.png")
print(output_dir / "validation_macro_f1_comparison.png")

print("\nCurrent best validation candidate:")
print("PCA 256 + SVM, Gamma = 0.0005")
print("Accuracy = 79.28%")
print("Macro F1 = 62.55%")
