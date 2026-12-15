import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from pathlib import Path

# Configuration
DEVICE = torch.device("cpu")
BATCH_SIZE = 8
EPOCHS = 3

print("Using device:", DEVICE)

# Dataset
class RetinalDataset(Dataset):
    def __init__(self, csv_path, transform):
        self.data = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = Path(row["Image_Path"])
        label = int(row["Diagnosis"])

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        return image, label


# Load pretrained ResNet50
weights = ResNet50_Weights.DEFAULT
transform = weights.transforms()

model = resnet50(weights=weights)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Unfreeze final ResNet block
for param in model.layer4.parameters():
    param.requires_grad = True

# Replace classification layer
model.fc = nn.Linear(model.fc.in_features, 5)

model = model.to(DEVICE)

# Load datasets
train_dataset = RetinalDataset(
    "results/train.csv", transform
)

val_dataset = RetinalDataset(
    "results/validation.csv", transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    [
        {"params": model.layer4.parameters(), "lr": 0.00001},
        {"params": model.fc.parameters(), "lr": 0.001}
    ],
    weight_decay=0.0001
)

# Save location
save_dir = Path("results/improvement_experiments/fine_tuning")
save_dir.mkdir(parents=True, exist_ok=True)

best_accuracy = 0.0

# Training
for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_accuracy = 100 * correct / total

    # Validation
    model.eval()
    val_correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total

    print(f"Training Loss: {train_loss / len(train_loader):.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss / len(val_loader):.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    # Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            save_dir / "best_finetuned_resnet50.pt"
        )

        print("Best model saved!")

print("\nFine-tuning completed!")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print("Model saved in:", save_dir)
