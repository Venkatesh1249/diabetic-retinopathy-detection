import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from pathlib import Path

DEVICE = torch.device("cpu")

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
        return image, int(row["Diagnosis"])

weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights)
model.fc = nn.Linear(model.fc.in_features, 5)

model.load_state_dict(torch.load(
    "results/improvement_experiments/fine_tuning/best_finetuned_resnet50.pt",
    map_location=DEVICE
))

model.fc = nn.Identity()
model = model.to(DEVICE)
model.eval()

dataset = RetinalDataset(
    "results/test.csv",
    weights.transforms()
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

features_list = []
labels_list = []

print("Extracting test features...")

with torch.no_grad():
    for i, (images, labels) in enumerate(loader):
        features = model(images.to(DEVICE))

        features_list.append(features.cpu().numpy())
        labels_list.append(labels.numpy())

        processed = min((i + 1) * 8, len(dataset))
        print(f"\rProcessed {processed}/{len(dataset)}", end="")

features = np.concatenate(features_list)
labels = np.concatenate(labels_list)

output_dir = Path(
    "results/improvement_experiments/fine_tuned_features"
)
np.save(output_dir / "test_features.npy", features)
np.save(output_dir / "test_labels.npy", labels)

print("\nTest features shape:", features.shape)
print("Test labels shape:", labels.shape)
print("Test feature extraction completed!")
