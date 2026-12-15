import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from pathlib import Path

DEVICE = torch.device("cpu")
BATCH_SIZE = 8

class RetinalDataset(Dataset):
    def __init__(self, csv_path, transform):
        self.data = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image = Image.open(row["Image_Path"]).convert("RGB")
        image = self.transform(image)
        label = int(row["Diagnosis"])
        return image, label

# Load fine-tuned ResNet50
weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
model.fc = nn.Linear(model.fc.in_features, 5)

checkpoint = torch.load(
    "results/improvement_experiments/fine_tuning/best_finetuned_resnet50.pt",
    map_location=DEVICE
)

model.load_state_dict(checkpoint)

# Remove classifier to obtain 2048 features
model.fc = nn.Identity()
model = model.to(DEVICE)
model.eval()

transform = weights.transforms()

output_dir = Path(
    "results/improvement_experiments/fine_tuned_features"
)
output_dir.mkdir(parents=True, exist_ok=True)

splits = {
    "train": "results/train.csv",
    "validation": "results/validation.csv"
}

for split, csv_path in splits.items():

    dataset = RetinalDataset(csv_path, transform)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_features = []
    all_labels = []

    print(f"\nExtracting {split} features...")

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader):

            images = images.to(DEVICE)
            features = model(images)

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

            processed = min(
                (batch_index + 1) * BATCH_SIZE,
                len(dataset)
            )
            print(
                f"\rProcessed {processed}/{len(dataset)}",
                end=""
            )

    features = np.concatenate(all_features)
    labels = np.concatenate(all_labels)

    np.save(output_dir / f"{split}_features.npy", features)
    np.save(output_dir / f"{split}_labels.npy", labels)

    print(f"\n{split} feature shape: {features.shape}")
    print(f"{split} label shape: {labels.shape}")

print("\nFine-tuned feature extraction completed!")
print("Saved in:", output_dir)
