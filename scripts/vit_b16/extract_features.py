from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torchvision.models import vit_b_16, ViT_B_16_Weights
from PIL import Image
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT / "results" / "vit_b16" / "features"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 4

print("Loading pretrained ViT-B/16...")

weights = ViT_B_16_Weights.DEFAULT
model = vit_b_16(weights=weights)

# Remove classification head to extract 768-dimensional features
model.heads = torch.nn.Identity()
model.eval()
model.to(DEVICE)

transform = weights.transforms()

print("ViT-B/16 loaded successfully.")
print("Feature dimension: 768")
print("Device:", DEVICE)


class RetinalDataset(Dataset):
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)
        self.transform = transform

        required = {"Image_Path", "Diagnosis"}
        if not required.issubset(self.data.columns):
            raise ValueError(f"CSV must contain columns: {required}")

        missing = [
            p for p in self.data["Image_Path"]
            if not Path(p).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} image files are missing. "
                f"First missing path: {missing[0]}"
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = row["Image_Path"]
        label = int(row["Diagnosis"])

        with Image.open(image_path) as img:
            image = img.convert("RGB")
            image = self.transform(image)

        return image, label


def extract_features(split):
    csv_path = ROOT / "results" / f"{split}.csv"

    print(f"\n========== {split.upper()} FEATURE EXTRACTION ==========")

    dataset = RetinalDataset(csv_path)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_features = []
    all_labels = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(DEVICE)

            features = model(images)

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

            processed = sum(len(x) for x in all_labels)
            print(f"Processed {processed} / {len(dataset)} images")

    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)

    np.save(FEATURE_DIR / f"{split}_features.npy", X)
    np.save(FEATURE_DIR / f"{split}_labels.npy", y)

    print("Features shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Saved successfully.")


for split in ["train", "validation", "test"]:
    extract_features(split)

print("\n========== ALL VIT FEATURE EXTRACTION COMPLETED ==========")
print("Feature files saved in:", FEATURE_DIR)
