"""PHASE 2 - Dataset inspection and exploratory data analysis (EDA).

Run from the project folder:
    python scripts/phase2_dataset_eda.py

Read-only on the dataset folder (config.DATASET_DIR). Inspects all CSVs and
every image, saves resumable per-image metadata, generates EDA charts in
results/graphs/, and writes:
    results/phase2_image_metadata.csv
    results/phase2_eda_report.json
    results/phase2_eda_summary.md
"""
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFile

from src import config
from src.utils import set_global_seed, timer

# Keep strict corruption detection (do NOT load truncated images silently)
ImageFile.LOAD_TRUNCATED_IMAGES = False

METADATA_CSV = config.RESULTS_DIR / "phase2_image_metadata.csv"
REPORT_JSON = config.RESULTS_DIR / "phase2_eda_report.json"
SUMMARY_MD = config.RESULTS_DIR / "phase2_eda_summary.md"

CHECKPOINT_EVERY = 500


def compute_file_sha256(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (16 hex chars) from a decoded PIL image."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def inspect_csv_parts():
    """Load all source CSVs, inspect schemas, nulls, duplicates, and orphan files."""
    if not config.DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {config.DATASET_DIR}. "
            "Check that the drive is connected or set APTOS_DIR."
        )

    part_summaries = []
    frames = []
    orphan_files = []

    for csv_name, img_rel in config.SOURCE_PARTS:
        csv_path = config.DATASET_DIR / csv_name
        img_dir = config.DATASET_DIR / img_rel
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing CSV file: {csv_path}")
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing image directory: {img_dir}")

        df = pd.read_csv(csv_path)
        source_name = Path(csv_name).stem

        # Check files on disk in this image directory
        disk_files = {
            e.name: Path(e.path)
            for e in os.scandir(img_dir)
            if e.is_file()
        }
        expected_names = {
            f"{str(val).strip()}{config.IMAGE_EXT}"
            for val in df[config.ID_COL].dropna()
        }
        extra_on_disk = sorted(set(disk_files.keys()) - expected_names)
        for fname in extra_on_disk:
            orphan_files.append({"source_part": source_name, "filename": fname})

        null_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
        dup_ids_in_part = int(df[config.ID_COL].duplicated().sum())

        df = df.copy()
        df["source_part"] = source_name
        df["image_rel_dir"] = img_rel
        df["image_path"] = df[config.ID_COL].apply(
            lambda x: str(img_dir / f"{str(x).strip()}{config.IMAGE_EXT}")
        )
        df["file_exists"] = df["image_path"].apply(lambda p: Path(p).is_file())

        part_summaries.append({
            "csv": csv_name,
            "source_part": source_name,
            "image_folder": img_rel,
            "rows": int(len(df)),
            "columns": list(df.columns[:2]),
            "dtypes": {col: str(dt) for col, dt in df.dtypes.items() if col in (config.ID_COL, config.LABEL_COL)},
            "null_counts": null_counts,
            "duplicate_ids_within_csv": dup_ids_in_part,
            "missing_images": int((~df["file_exists"]).sum()),
            "extra_files_on_disk": len(extra_on_disk),
            "images_on_disk": len(disk_files),
        })
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    return merged, part_summaries, orphan_files


def inspect_all_images(merged: pd.DataFrame) -> pd.DataFrame:
    """Open, decode, validate, measure, and hash every image (resumable)."""
    existing_map = {}
    if METADATA_CSV.is_file():
        prev = pd.read_csv(METADATA_CSV)
        for row in prev.to_dict(orient="records"):
            # Only reuse records that match the same source path and didn't error
            existing_map[(row[config.ID_COL], row["source_part"])] = row
        print(f"Resuming from {len(existing_map)} cached rows in {METADATA_CSV.name}")

    records = []
    processed_new = 0
    total = len(merged)

    for idx, row in enumerate(merged.itertuples(index=False), start=1):
        id_code = getattr(row, config.ID_COL)
        diagnosis = int(getattr(row, config.LABEL_COL))
        source_part = row.source_part
        img_path = Path(row.image_path)
        key = (id_code, source_part)

        if key in existing_map and existing_map[key].get("image_path") == str(img_path):
            records.append(existing_map[key])
            continue

        rec = {
            config.ID_COL: id_code,
            config.LABEL_COL: diagnosis,
            "class_name": config.CLASS_NAMES.get(diagnosis, "Unknown"),
            "source_part": source_part,
            "image_path": str(img_path),
            "file_exists": bool(img_path.is_file()),
            "file_size_kb": None,
            "width": None,
            "height": None,
            "aspect_ratio": None,
            "mode": None,
            "channels": None,
            "mean_brightness": None,
            "std_brightness": None,
            "is_corrupt": False,
            "error": "",
            "file_sha256": "",
            "dhash": "",
        }

        if not rec["file_exists"]:
            rec["is_corrupt"] = True
            rec["error"] = "File missing"
        else:
            try:
                rec["file_size_kb"] = round(img_path.stat().st_size / 1024.0, 2)
                rec["file_sha256"] = compute_file_sha256(img_path)
                with Image.open(img_path) as im:
                    im.load()  # forces full pixel decode to catch truncated PNGs
                    w, h = im.size
                    rec["width"] = int(w)
                    rec["height"] = int(h)
                    rec["aspect_ratio"] = round(w / h, 4) if h > 0 else None
                    rec["mode"] = str(im.mode)
                    rec["channels"] = len(im.getbands())
                    rec["dhash"] = compute_dhash(im)

                    rgb = im.convert("RGB")
                    small = np.asarray(rgb.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
                    rec["mean_brightness"] = round(float(small.mean()), 2)
                    rec["std_brightness"] = round(float(small.std()), 2)
            except Exception as exc:
                rec["is_corrupt"] = True
                rec["error"] = f"{type(exc).__name__}: {exc}"

        records.append(rec)
        processed_new += 1

        if processed_new % CHECKPOINT_EVERY == 0 or idx == total:
            pd.DataFrame(records).to_csv(METADATA_CSV, index=False)
            print(f"  Inspected {idx}/{total} images ({processed_new} newly scanned)...")

    df_meta = pd.DataFrame(records)
    df_meta.to_csv(METADATA_CSV, index=False)
    return df_meta


def analyze_duplicates(df_meta: pd.DataFrame, hamming_threshold: int = 2):
    """Find exact byte duplicates (SHA-256) and perceptual near-duplicates (dHash)."""
    valid = df_meta[~df_meta["is_corrupt"]].copy()

    # 1) Exact byte duplicates
    exact_groups = []
    for sha, grp in valid.groupby("file_sha256"):
        if len(grp) > 1:
            labels = sorted(grp[config.LABEL_COL].unique().tolist())
            exact_groups.append({
                "file_sha256": sha,
                "count": int(len(grp)),
                "id_codes": grp[config.ID_COL].tolist(),
                "diagnoses": grp[config.LABEL_COL].tolist(),
                "source_parts": grp["source_part"].tolist(),
                "conflicting_labels": len(labels) > 1,
            })

    # 2) Perceptual near-duplicates using dHash + Union-Find
    hashes = valid["dhash"].tolist()
    n = len(hashes)
    ints = np.array([int(h, 16) for h in hashes], dtype=np.uint64)

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Vectorized Hamming distance check (3662 x 3662 is small, ~13M uint64 XORs)
    # Process in chunks to keep RAM tiny
    chunk = 256
    for i in range(0, n, chunk):
        end = min(i + chunk, n)
        xor_mat = ints[i:end, None] ^ ints[None, :]
        # Popcount via byte lookup table
        xor_bytes = xor_mat.view(np.uint8).reshape(end - i, n, 8)
        # Use bit unpack or precomputed popcount table
        dists = _POPCOUNT_LUT[xor_bytes].sum(axis=2)
        rows_idx, cols_idx = np.where(dists <= hamming_threshold)
        for r, c in zip(rows_idx.tolist(), cols_idx.tolist()):
            gi = i + r
            if c > gi:
                union(gi, c)

    clusters = defaultdict(list)
    for idx in range(n):
        clusters[find(idx)].append(idx)

    near_dup_groups = []
    cluster_id_col = np.full(len(df_meta), -1, dtype=int)
    valid_indices = valid.index.tolist()

    group_counter = 0
    for root, members in clusters.items():
        if len(members) > 1:
            sub = valid.iloc[members]
            labels = sorted(sub[config.LABEL_COL].unique().tolist())
            parts = sorted(sub["source_part"].unique().tolist())
            near_dup_groups.append({
                "group_id": group_counter,
                "count": int(len(sub)),
                "id_codes": sub[config.ID_COL].tolist(),
                "diagnoses": sub[config.LABEL_COL].tolist(),
                "source_parts": sub["source_part"].tolist(),
                "unique_dhashes": int(sub["dhash"].nunique()),
                "conflicting_labels": len(labels) > 1,
                "cross_source_part": len(parts) > 1,
            })
            for m in members:
                cluster_id_col[valid_indices[m]] = group_counter
            group_counter += 1

    # Assign unique group IDs to singletons too for Phase 4 convenience
    for idx in range(len(df_meta)):
        if cluster_id_col[idx] == -1:
            cluster_id_col[idx] = group_counter
            group_counter += 1

    df_meta["dup_group_id"] = cluster_id_col
    df_meta.to_csv(METADATA_CSV, index=False)

    return exact_groups, near_dup_groups


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def plot_class_distribution(df_meta: pd.DataFrame):
    """Save overall + per-source-CSV class distribution bar chart."""
    sns_palette = ["#2b8cbe", "#7bccc4", "#fed976", "#fd8d3c", "#e31a1c"]
    counts = df_meta[config.LABEL_COL].value_counts().sort_index()
    total = len(df_meta)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # Left: overall distribution
    ax = axes[0]
    labels = [f"{g}: {config.CLASS_NAMES[g]}" for g in range(config.NUM_CLASSES)]
    vals = [int(counts.get(g, 0)) for g in range(config.NUM_CLASSES)]
    bars = ax.bar(labels, vals, color=sns_palette, edgecolor="#222222", linewidth=0.7)
    ax.set_title(f"Overall DR Severity Class Distribution (N = {total:,})", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.set_xlabel("DR Grade", fontsize=11)
    ax.tick_params(axis="x", rotation=18)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / total
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.02,
                f"{v:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Right: stacked/grouped percentage by source CSV
    ax2 = axes[1]
    ct = pd.crosstab(df_meta["source_part"], df_meta[config.LABEL_COL], normalize="index") * 100.0
    order = ["train_1", "valid", "test"]
    ct = ct.reindex([o for o in order if o in ct.index])
    x = np.arange(len(ct.index))
    width = 0.15
    for g in range(config.NUM_CLASSES):
        y = [ct.loc[idx, g] if g in ct.columns else 0.0 for idx in ct.index]
        ax2.bar(x + (g - 2) * width, y, width=width, label=f"Grade {g}", color=sns_palette[g], edgecolor="#222222", linewidth=0.5)
    ax2.set_title("Class Proportions Across Existing CSV Files (%)", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{idx}.csv" for idx in ct.index], fontsize=10.5)
    ax2.set_ylabel("Percentage within CSV (%)", fontsize=11)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(title="DR Grade", fontsize=9)

    plt.tight_layout()
    out_path = config.GRAPHS_DIR / "phase2_class_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sample_images(df_meta: pd.DataFrame, samples_per_class: int = 3):
    """Save a 5x3 grid of representative retinal fundus images across all 5 grades."""
    valid = df_meta[~df_meta["is_corrupt"]]
    fig, axes = plt.subplots(config.NUM_CLASSES, samples_per_class,
                             figsize=(4.2 * samples_per_class, 3.6 * config.NUM_CLASSES), dpi=140)
    fig.suptitle("Representative Retinal Fundus Images Across All Five DR Grades",
                 fontsize=14, fontweight="bold", y=0.995)

    rng = np.random.default_rng(config.SEED)
    for g in range(config.NUM_CLASSES):
        sub = valid[valid[config.LABEL_COL] == g]
        n_pick = min(samples_per_class, len(sub))
        chosen_idx = rng.choice(sub.index.to_numpy(), size=n_pick, replace=False)
        for col in range(samples_per_class):
            ax = axes[g, col]
            ax.axis("off")
            if col < n_pick:
                row = sub.loc[chosen_idx[col]]
                with Image.open(row["image_path"]) as im:
                    thumb = im.convert("RGB").resize((320, 240), Image.Resampling.BILINEAR)
                    ax.imshow(thumb)
                ax.set_title(
                    f"Grade {g} ({config.CLASS_NAMES[g]})\n"
                    f"id: {row[config.ID_COL]} | {int(row['width'])}x{int(row['height'])}",
                    fontsize=9.5,
                )

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path = config.GRAPHS_DIR / "phase2_sample_images.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_resolutions(df_meta: pd.DataFrame):
    """Save image resolution scatter plot, aspect ratio histogram, and file size plot."""
    valid = df_meta[~df_meta["is_corrupt"]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    # 1) Width vs Height scatter (top unique sizes annotated)
    ax = axes[0]
    size_counts = valid.groupby(["width", "height"]).size().reset_index(name="count")
    sc = ax.scatter(size_counts["width"], size_counts["height"],
                    s=np.clip(size_counts["count"] * 1.5, 25, 450),
                    c=size_counts["count"], cmap="viridis", alpha=0.82, edgecolors="#222222")
    fig.colorbar(sc, ax=ax, label="Image count")
    ax.set_title("Image Resolutions (Width vs Height)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.grid(True, linestyle="--", alpha=0.4)

    # 2) Aspect ratios
    ax2 = axes[1]
    ar = valid["aspect_ratio"].dropna()
    ax2.hist(ar, bins=30, color="#41b6c4", edgecolor="#222222", linewidth=0.6)
    ax2.axvline(1.0, color="#e31a1c", linestyle="--", linewidth=1.2, label="1:1 (square)")
    ax2.axvline(ar.median(), color="#081d58", linestyle="-.", linewidth=1.2, label=f"Median ({ar.median():.2f})")
    ax2.set_title("Aspect Ratio Distribution (Width / Height)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Aspect Ratio")
    ax2.set_ylabel("Number of Images")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # 3) File sizes
    ax3 = axes[2]
    kb = valid["file_size_kb"].dropna()
    ax3.hist(kb / 1024.0, bins=30, color="#fe9929", edgecolor="#222222", linewidth=0.6)
    ax3.set_title("Image File Size Distribution (MB)", fontsize=11.5, fontweight="bold")
    ax3.set_xlabel("File Size (MB)")
    ax3.set_ylabel("Number of Images")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path = config.GRAPHS_DIR / "phase2_image_resolutions.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_summary_markdown(report: dict, df_meta: pd.DataFrame):
    """Write a plain-English academic EDA summary."""
    cls_lines = []
    for g in range(config.NUM_CLASSES):
        c = report["class_distribution"][str(g)]
        cls_lines.append(f"| {g} | {c['name']} | {c['count']:,} | {c['percentage']:.2f}% |")

    part_lines = []
    for p in report["csv_parts"]:
        part_lines.append(
            f"| `{p['csv']}` | {p['rows']:,} | {p['images_on_disk']:,} | "
            f"{sum(p['null_counts'].values())} | {p['duplicate_ids_within_csv']} | {p['missing_images']} |"
        )

    top_res_lines = []
    for r in report["resolution_summary"]["top_10_resolutions"]:
        top_res_lines.append(f"| {r['width']} x {r['height']} | {r['aspect_ratio']:.3f} | {r['count']:,} ({r['percentage']:.1f}%) |")

    dup_exact = report["duplicate_analysis"]["exact_byte_duplicate_groups"]
    dup_near = report["duplicate_analysis"]["near_duplicate_groups"]
    conflicts = report["duplicate_analysis"]["near_duplicate_conflicting_label_groups"]
    cross_part = report["duplicate_analysis"]["near_duplicate_cross_source_groups"]

    md = f"""# Phase 2: Dataset Inspection and Exploratory Data Analysis (EDA)

Generated: {report['created_utc']}
Dataset location: `{report['dataset_dir']}`

## 1. Dataset Overview and File Checks

The APTOS 2019 dataset copy contains three labelled CSV files and matching `.png` image folders:

| CSV File | Rows | Images on Disk | Null Values | Duplicate IDs | Missing Images |
|---|---:|---:|---:|---:|---:|
{chr(10).join(part_lines)}

- **Total rows after merging**: **{report['total_rows']:,}**
- **Column types**: `id_code` (`object` / string), `diagnosis` (`int64`, values `0` to `4`).
- **Unique `id_code` values across all CSVs**: **{report['unique_ids_total']:,}** (duplicate IDs across files: **{report['duplicate_ids_across_all']:,}**).
- **Orphan images on disk (not listed in any CSV)**: **{report['orphan_files_count']}**.
- **Corrupt or unreadable images**: **{report['corrupt_images_count']}** out of {report['total_rows']:,}.

### First 5 Rows (Merged Dataset)

```
{df_meta[['id_code', 'diagnosis', 'class_name', 'source_part', 'width', 'height']].head(5).to_string(index=False)}
```

### Last 5 Rows (Merged Dataset)

```
{df_meta[['id_code', 'diagnosis', 'class_name', 'source_part', 'width', 'height']].tail(5).to_string(index=False)}
```

## 2. Class Distribution and Imbalance

| Grade | DR Category | Count | Percentage |
|---:|---|---:|---:|
{chr(10).join(cls_lines)}

**Key observation (Simple English):**
The dataset is **strongly imbalanced**. Almost half of all images (**{report['class_distribution']['0']['percentage']:.1f}%**) belong to Grade 0 (No DR), while severe stages are much rarer — Grade 3 (Severe DR) has only **{report['class_distribution']['3']['count']}** images (**{report['class_distribution']['3']['percentage']:.2f}%**) and Grade 4 (Proliferative DR) has **{report['class_distribution']['4']['count']}** images (**{report['class_distribution']['4']['percentage']:.2f}%**). Because of this imbalance, accuracy alone would be misleading, so we will use **class weighting**, **stratified splitting**, and **macro F1 / quadratic weighted kappa** in later phases.

## 3. Image Resolutions, Channels, and Aspect Ratios

- **Color mode**: {report['resolution_summary']['modes']}
- **Width range**: {report['resolution_summary']['min_width']} px to {report['resolution_summary']['max_width']} px (median {report['resolution_summary']['median_width']} px)
- **Height range**: {report['resolution_summary']['min_height']} px to {report['resolution_summary']['max_height']} px (median {report['resolution_summary']['median_height']} px)
- **Aspect ratio range**: {report['resolution_summary']['min_aspect_ratio']:.3f} to {report['resolution_summary']['max_aspect_ratio']:.3f} (median {report['resolution_summary']['median_aspect_ratio']:.3f})
- **Unique resolutions**: {report['resolution_summary']['unique_resolutions_count']}
- **File size**: {report['resolution_summary']['min_file_size_kb']:.1f} KB to {report['resolution_summary']['max_file_size_kb']:.1f} KB (median {report['resolution_summary']['median_file_size_kb']:.1f} KB)

Top 10 most common image resolutions:

| Resolution (W x H) | Aspect Ratio | Count (%) |
|---|---:|---|
{chr(10).join(top_res_lines)}

**Key observation:** Images come from different retinal cameras with varying dimensions and black borders around the circular fundus. Resizing directly to `224 x 224` (ResNet-50 input size) changes aspect ratios slightly unless cropped/padded carefully, which we will examine in Phase 3.

## 4. Duplicate Image Content Analysis

- **Exact byte-identical duplicate groups (SHA-256)**: **{dup_exact}** ({report['duplicate_analysis']['exact_byte_duplicate_images']} images involved).
- **Perceptual near-duplicate groups (dHash Hamming distance <= 2)**: **{dup_near}** ({report['duplicate_analysis']['near_duplicate_images']} images involved).
- **Near-duplicate groups with conflicting labels**: **{conflicts}**.
- **Near-duplicate groups spanning across existing CSV files (`train_1`, `valid`, `test`)**: **{cross_part}**.

**Why this matters:**
Some retinal photos appear more than once under different `id_code`s (and sometimes even in different CSV files of the pre-cut copy, or with different clinician grades). In Phase 4, we will use `dup_group_id` from `results/phase2_image_metadata.csv` so all copies of the same underlying photo stay in the **same split** (no train/val/test data leakage).

## 5. Generated Files

- `results/phase2_image_metadata.csv` — full per-image table (dimensions, brightness, corruption status, SHA-256, dHash, duplicate group ID).
- `results/phase2_eda_report.json` — structured metrics for downstream scripts and dashboard.
- `results/graphs/phase2_class_distribution.png` — class counts and percentages chart.
- `results/graphs/phase2_sample_images.png` — sample retinal images from all 5 DR grades.
- `results/graphs/phase2_image_resolutions.png` — width/height, aspect ratio, and file size distributions.
"""
    SUMMARY_MD.write_text(md, encoding="utf-8")


def main():
    set_global_seed(config.SEED)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("PHASE 2: DATASET INSPECTION AND EXPLORATORY DATA ANALYSIS")
    print("=" * 78)

    with timer("CSV inspection"):
        merged, part_summaries, orphan_files = inspect_csv_parts()

    print(f"\nMerged dataset dimensions: {merged.shape[0]} rows x {merged.shape[1]} columns")
    print("First 5 rows:")
    print(merged[[config.ID_COL, config.LABEL_COL, "source_part"]].head(5).to_string(index=False))
    print("\nLast 5 rows:")
    print(merged[[config.ID_COL, config.LABEL_COL, "source_part"]].tail(5).to_string(index=False))

    dup_ids_all = int(merged[config.ID_COL].duplicated().sum())
    print(f"\nUnique id_code total: {merged[config.ID_COL].nunique()} (duplicates across all CSVs: {dup_ids_all})")
    print(f"Orphan files on disk: {len(orphan_files)}")

    with timer("Full image decode + hashing"):
        df_meta = inspect_all_images(merged)

    corrupt_df = df_meta[df_meta["is_corrupt"]]
    print(f"\nCorrupt / unreadable images: {len(corrupt_df)}")
    if len(corrupt_df) > 0:
        print(corrupt_df[[config.ID_COL, "source_part", "error"]].to_string(index=False))

    with timer("Duplicate content analysis"):
        exact_groups, near_dup_groups = analyze_duplicates(df_meta, hamming_threshold=2)

    conflict_groups = [g for g in near_dup_groups if g["conflicting_labels"]]
    cross_groups = [g for g in near_dup_groups if g["cross_source_part"]]
    print(f"Exact SHA-256 duplicate groups: {len(exact_groups)}")
    print(f"Near-duplicate (dHash <= 2) groups: {len(near_dup_groups)}")
    print(f"  - with conflicting labels: {len(conflict_groups)}")
    print(f"  - spanning multiple source CSVs: {len(cross_groups)}")

    # Class distribution
    counts = df_meta[config.LABEL_COL].value_counts().sort_index()
    total = len(df_meta)
    class_dist = {}
    print("\nClass distribution:")
    for g in range(config.NUM_CLASSES):
        cnt = int(counts.get(g, 0))
        pct = round(100.0 * cnt / total, 4)
        class_dist[str(g)] = {"name": config.CLASS_NAMES[g], "count": cnt, "percentage": pct}
        print(f"  Grade {g} ({config.CLASS_NAMES[g]:<16}): {cnt:>5} ({pct:5.2f}%)")

    # Resolution summary
    valid = df_meta[~df_meta["is_corrupt"]]
    top_res_df = (
        valid.groupby(["width", "height", "aspect_ratio"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(10)
    )
    top_res_list = [
        {
            "width": int(r["width"]),
            "height": int(r["height"]),
            "aspect_ratio": float(r["aspect_ratio"]),
            "count": int(r["count"]),
            "percentage": round(100.0 * r["count"] / len(valid), 2),
        }
        for _, r in top_res_df.iterrows()
    ]

    resolution_summary = {
        "modes": {str(k): int(v) for k, v in valid["mode"].value_counts().items()},
        "unique_resolutions_count": int(valid.groupby(["width", "height"]).ngroups),
        "min_width": int(valid["width"].min()),
        "max_width": int(valid["width"].max()),
        "median_width": int(valid["width"].median()),
        "min_height": int(valid["height"].min()),
        "max_height": int(valid["height"].max()),
        "median_height": int(valid["height"].median()),
        "min_aspect_ratio": round(float(valid["aspect_ratio"].min()), 4),
        "max_aspect_ratio": round(float(valid["aspect_ratio"].max()), 4),
        "median_aspect_ratio": round(float(valid["aspect_ratio"].median()), 4),
        "min_file_size_kb": round(float(valid["file_size_kb"].min()), 2),
        "max_file_size_kb": round(float(valid["file_size_kb"].max()), 2),
        "median_file_size_kb": round(float(valid["file_size_kb"].median()), 2),
        "mean_brightness_overall": round(float(valid["mean_brightness"].mean()), 2),
        "top_10_resolutions": top_res_list,
    }

    with timer("Generate EDA plots"):
        p_cls = plot_class_distribution(df_meta)
        p_smp = plot_sample_images(df_meta, samples_per_class=3)
        p_res = plot_resolutions(df_meta)

    report = {
        "phase": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_dir": str(config.DATASET_DIR),
        "total_rows": int(total),
        "unique_ids_total": int(merged[config.ID_COL].nunique()),
        "duplicate_ids_across_all": dup_ids_all,
        "orphan_files_count": len(orphan_files),
        "orphan_files": orphan_files[:50],
        "corrupt_images_count": int(len(corrupt_df)),
        "corrupt_images": corrupt_df[[config.ID_COL, "source_part", "error"]].to_dict(orient="records"),
        "csv_parts": part_summaries,
        "class_distribution": class_dist,
        "resolution_summary": resolution_summary,
        "duplicate_analysis": {
            "exact_byte_duplicate_groups": len(exact_groups),
            "exact_byte_duplicate_images": sum(g["count"] for g in exact_groups),
            "exact_groups_sample": exact_groups[:20],
            "hamming_threshold": 2,
            "near_duplicate_groups": len(near_dup_groups),
            "near_duplicate_images": sum(g["count"] for g in near_dup_groups),
            "near_duplicate_conflicting_label_groups": len(conflict_groups),
            "near_duplicate_cross_source_groups": len(cross_groups),
            "near_groups_sample": near_dup_groups[:25],
        },
        "graphs": [str(p_cls), str(p_smp), str(p_res)],
    }

    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_summary_markdown(report, df_meta)

    print("\nSaved outputs:")
    print(" ", METADATA_CSV)
    print(" ", REPORT_JSON)
    print(" ", SUMMARY_MD)
    for gpath in report["graphs"]:
        print(" ", gpath)
    print("\nPHASE 2 COMPLETE.")


if __name__ == "__main__":
    main()
