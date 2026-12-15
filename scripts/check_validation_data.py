import numpy as np

files = [
    "results/features/validation_features.npy",
    "results/features/validation_labels.npy"
]

for file in files:
    data = np.load(file)
    print("\nFile:", file)
    print("Shape:", data.shape)
    print("Data type:", data.dtype)
