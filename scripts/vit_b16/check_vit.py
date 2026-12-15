import torch
import torchvision
from torchvision.models import vit_b_16, ViT_B_16_Weights

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())

print("\nChecking Vision Transformer...")
print("ViT-B/16 is available.")

print("\nViT-B/16 experiment environment check completed.")
