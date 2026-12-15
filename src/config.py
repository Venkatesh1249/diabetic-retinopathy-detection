"""Central configuration for the Diabetic Retinopathy project.

Every script, notebook and the Streamlit app imports its settings from here,
so training and prediction always use exactly the same values.
"""
import os
from pathlib import Path

# ---- Locations -------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Raw APTOS 2019 data. It stays where it is (external drive); it is only read.
# Set the APTOS_DIR environment variable if the drive letter or folder changes.
DATASET_DIR = Path(os.environ.get("APTOS_DIR", r"D:\teaaaamm\final project\archive"))

# This copy of APTOS 2019 comes already cut into three labelled parts.
# All three hold labelled images from the original competition train.csv,
# so the project merges them and makes its own 70/15/15 split (Phase 4).
# (csv file, image folder)
SOURCE_PARTS = [
    ("train_1.csv", "train_images/train_images"),
    ("valid.csv",   "val_images/val_images"),
    ("test.csv",    "test_images/test_images"),
]
ID_COL = "id_code"
LABEL_COL = "diagnosis"
IMAGE_EXT = ".png"

SPLITS_DIR   = PROJECT_ROOT / "dataset"      # our own split CSV files
FEATURES_DIR = PROJECT_ROOT / "features"     # saved ResNet-50 feature vectors
MODELS_DIR   = PROJECT_ROOT / "models"
RESULTS_DIR  = PROJECT_ROOT / "results"
GRAPHS_DIR   = RESULTS_DIR / "graphs"

# ---- Experiment settings ---------------------------------------------------
SEED        = 42
IMG_SIZE    = (224, 224)      # input size expected by ResNet-50
BATCH_SIZE  = 8               # small, because this machine runs on CPU
NUM_CLASSES = 5
CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

# Hold-out split of all labelled images.
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
