import pandas as pd
import shutil
from pathlib import Path

image_dirs = {
    "TRAIN": Path(r"D:\teaaaamm\final project\archive\train_images\train_images"),
    "VALIDATION": Path(r"D:\teaaaamm\final project\archive\val_images\val_images"),
    "TEST": Path(r"D:\teaaaamm\final project\archive\test_images\test_images")
}

csv_files = {
    "TRAIN": Path("results/train.csv"),
    "VALIDATION": Path("results/validation.csv"),
    "TEST": Path("results/test.csv")
}

output_root = Path("MENTOR_REVIEW_FILES/CATEGORIZED_IMAGES")

class_names = {
    0: "0_No_DR",
    1: "1_Mild_DR",
    2: "2_Moderate_DR",
    3: "3_Severe_DR",
    4: "4_Proliferative_DR"
}

total_copied = 0
total_missing = 0

for split in ["TRAIN", "VALIDATION", "TEST"]:

    df = pd.read_csv(csv_files[split])
    source_dir = image_dirs[split]

    counts = {i: 0 for i in range(5)}
    missing = 0

    print("\n==========", split, "IMAGES ==========")

    for _, row in df.iterrows():

        filename = Path(str(row["Image_Path"])).name
        diagnosis = int(row["Diagnosis"])

        source_path = Path(str(row["Image_Path"]))

        if not source_path.is_file():
            source_path = source_dir / filename

        if diagnosis not in class_names:
            print("Invalid diagnosis:", diagnosis, filename)
            continue

        if not source_path.is_file():
            missing += 1
            continue

        destination = output_root / (split + "_IMAGES") / class_names[diagnosis]
        destination.mkdir(parents=True, exist_ok=True)

        shutil.copy2(source_path, destination / filename)

        counts[diagnosis] += 1

    for label, count in counts.items():
        print(class_names[label], ":", count)

    print("Total copied:", sum(counts.values()))
    print("Missing images:", missing)

    total_copied += sum(counts.values())
    total_missing += missing

print("\n========== FINAL SUMMARY ==========")
print("Total images copied:", total_copied)
print("Total missing images:", total_missing)
print("Output location:", output_root.resolve())
