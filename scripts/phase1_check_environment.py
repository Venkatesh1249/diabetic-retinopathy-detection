"""PHASE 1 - Environment setup check.

Run from the project folder:
    python scripts/phase1_check_environment.py

It changes nothing in the dataset. It checks the Python environment, the
project folders, the dataset location, the pretrained ResNet-50 weights,
the compute device and the random seeds, then saves:
    results/environment_report.json
    requirements.txt
"""
import importlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")       # hide TensorFlow info messages

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config                                    # noqa: E402
from src.utils import configure_gpu, process_memory_mb, set_global_seed   # noqa: E402

# import name -> pip package name
REQUIRED = {
    "tensorflow": "tensorflow",
    "sklearn":    "scikit-learn",
    "cv2":        "opencv-python-headless",
    "PIL":        "pillow",
    "numpy":      "numpy",
    "pandas":     "pandas",
    "matplotlib": "matplotlib",
    "seaborn":    "seaborn",
    "joblib":     "joblib",
    "streamlit":  "streamlit",
}
FOLDERS = ["dataset", "notebooks", "src", "scripts", "features", "models",
           "results", "results/graphs", "app", "tests"]


def section(title):
    print(f"\n--- {title} " + "-" * max(0, 70 - len(title)))


# 1) Libraries ---------------------------------------------------------------
section("1. Python and libraries")
versions, import_errors = {}, {}
for mod_name, pip_name in REQUIRED.items():
    try:
        mod = importlib.import_module(mod_name)
        versions[pip_name] = getattr(mod, "__version__", "unknown")
    except Exception as exc:
        import_errors[pip_name] = f"{type(exc).__name__}: {exc}"
try:
    import keras
    versions["keras"] = keras.__version__
except Exception:
    pass
print("Python   :", platform.python_version())
print("Platform :", platform.platform())
for name, ver in versions.items():
    print(f"  {name:<24} {ver}")
for name, err in import_errors.items():
    print(f"  {name:<24} IMPORT FAILED - {err}")
if import_errors:
    sys.exit("Stop: install the missing libraries first (pip install -r requirements.txt).")

import cv2                                                # noqa: E402
import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402
import tensorflow as tf                                   # noqa: E402

# 2) Project folders ---------------------------------------------------------
section("2. Project folders")
for rel in FOLDERS:
    (PROJECT_ROOT / rel).mkdir(parents=True, exist_ok=True)
folders_ok = all((PROJECT_ROOT / rel).is_dir() for rel in FOLDERS)
config_ok = (config.PROJECT_ROOT == PROJECT_ROOT and len(config.CLASS_NAMES) == 5
             and abs(config.TRAIN_FRAC + config.VAL_FRAC + config.TEST_FRAC - 1.0) < 1e-9)
print("Project root :", PROJECT_ROOT)
print("Folders OK   :", folders_ok)
print("Config OK    :", config_ok)

# 3) Dataset location (existence and counts only - full checks are Phase 2) ---
section("3. Dataset location")
print("Dataset folder:", config.DATASET_DIR)
dataset_listing, dataset_ok, sample_images = [], config.DATASET_DIR.is_dir(), []
if dataset_ok:
    for csv_name, img_rel in config.SOURCE_PARTS:
        csv_path, img_dir = config.DATASET_DIR / csv_name, config.DATASET_DIR / img_rel
        rows = len(pd.read_csv(csv_path)) if csv_path.is_file() else None
        images = None
        if img_dir.is_dir():
            names = sorted(e.name for e in os.scandir(img_dir)
                           if e.is_file() and e.name.lower().endswith(config.IMAGE_EXT))
            images = len(names)
            sample_images += [img_dir / n for n in names[:3]]
        dataset_listing.append({"csv": csv_name, "rows": rows, "image_folder": img_rel, "images": images})
        print(f"  {csv_name:<12} rows: {rows!s:<6} {img_rel:<28} images: {images}")
        dataset_ok = dataset_ok and rows is not None and images is not None
    total_rows = sum(p["rows"] or 0 for p in dataset_listing)
    total_images = sum(p["images"] or 0 for p in dataset_listing)
    print(f"  TOTAL        rows: {total_rows:<6} {'':<28} images: {total_images}")
else:
    total_rows = total_images = 0
    print("  NOT FOUND. Connect the external drive or set the APTOS_DIR environment variable.")

# 4) Compute device ----------------------------------------------------------
section("4. Compute device")
gpus = configure_gpu()
print("CPU cores           :", os.cpu_count())
print("GPUs seen by TF     :", gpus or "none (CPU will be used)")

# 5) Pretrained ResNet-50 and a real test run ----------------------------------
section("5. Pretrained ResNet-50 (ImageNet) test")
resnet_ok, feature_dim, sec_per_image, weights_error = False, None, None, None
try:
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input

    start = time.perf_counter()
    extractor = ResNet50(weights="imagenet", include_top=False, pooling="avg",
                         input_shape=(*config.IMG_SIZE, 3))
    feature_dim = int(extractor.output_shape[-1])
    print(f"Model loaded in     : {time.perf_counter() - start:.1f} s")
    print(f"Parameters          : {extractor.count_params():,}")
    print(f"Feature vector size : {feature_dim}")

    if sample_images:
        start = time.perf_counter()
        batch = []
        for path in sample_images:
            bgr = cv2.imread(str(path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            batch.append(cv2.resize(rgb, config.IMG_SIZE, interpolation=cv2.INTER_AREA))
        read_sec = (time.perf_counter() - start) / len(sample_images)
        x = preprocess_input(np.asarray(batch, dtype=np.float32))
        # One compiled function that accepts any batch size. Keras predict()
        # re-compiles the network whenever the last batch is smaller, which
        # costs many seconds on a CPU, so the project calls the model this way.
        @tf.function(input_signature=[tf.TensorSpec([None, *config.IMG_SIZE, 3], tf.float32)])
        def extract(images):
            return extractor(images, training=False)

        extract(tf.constant(x))                                      # warm-up, not timed
        start = time.perf_counter()
        features = extract(tf.constant(x)).numpy()
        model_sec = (time.perf_counter() - start) / len(sample_images)
        sec_per_image = read_sec + model_sec
        resnet_ok = features.shape == (len(sample_images), 2048) and bool(np.isfinite(features).all())
        print(f"Test images         : {len(sample_images)} real images from the dataset")
        print(f"Output shape        : {features.shape}")
        print(f"Read + resize       : {read_sec:.2f} s per image")
        print(f"ResNet-50           : {model_sec:.2f} s per image")
        if total_images:
            print(f"Estimated time for all {total_images} images: "
                  f"{sec_per_image * total_images / 60:.0f} minutes on this device")
    else:
        resnet_ok = feature_dim == 2048
except Exception as exc:
    weights_error = f"{type(exc).__name__}: {exc}"
    print("ResNet-50 test FAILED:", weights_error[:300])

# 6) Seeds -------------------------------------------------------------------
section("6. Random seed test")


def draw():
    set_global_seed(config.SEED)
    return (random.random(), np.random.rand(3).round(6).tolist(),
            tf.random.uniform((3,)).numpy().round(6).tolist())


first, second = draw(), draw()
seed_ok = first == second
set_global_seed(config.SEED)
print("Seed       :", config.SEED)
print("Draw 1     :", first)
print("Draw 2     :", second)
print("Identical  :", seed_ok)

# 7) Save report and requirements ----------------------------------------------
def dist_version(dist_name, fallback):
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return fallback


cv_version = versions["opencv-python-headless"]
for dist in importlib_metadata.packages_distributions().get("cv2", []):
    cv_version = dist_version(dist, cv_version)
    break
lines = []
for pip_name in REQUIRED.values():
    ver = cv_version if pip_name == "opencv-python-headless" else dist_version(pip_name, versions[pip_name])
    lines.append(f"{pip_name}=={ver}")
(PROJECT_ROOT / "requirements.txt").write_text(
    "# Library versions of the environment used for training (written by Phase 1).\n"
    f"# Python {platform.python_version()} on {platform.system()}\n" + "\n".join(lines) + "\n")

checks = [
    ("Python 3.9 or newer",              "PASS" if sys.version_info >= (3, 9) else "FAIL", platform.python_version()),
    ("All libraries import",             "PASS", f"{len(REQUIRED)} of {len(REQUIRED)}"),
    ("Project folders created",          "PASS" if folders_ok else "FAIL", ""),
    ("src/config.py is valid",           "PASS" if config_ok else "FAIL", ""),
    ("Dataset files found",              "PASS" if dataset_ok else "FAIL", f"{total_rows} labelled rows, {total_images} images"),
    ("CSV rows match image count",       "PASS" if dataset_ok and total_rows == total_images else "WARN", "full check in Phase 2"),
    ("ResNet-50 ImageNet weights load",  "PASS" if feature_dim == 2048 else "FAIL", weights_error or "2048 features"),
    ("ResNet-50 runs on real images",    "PASS" if resnet_ok else "FAIL", f"{sec_per_image:.2f} s per image" if sec_per_image else ""),
    ("GPU available",                    "PASS" if gpus else "WARN", ", ".join(gpus) or "no GPU - CPU is used"),
    ("Random seed reproducibility",      "PASS" if seed_ok else "FAIL", f"seed {config.SEED}"),
]
report = {
    "phase": 1,
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "python": platform.python_version(),
    "platform": platform.platform(),
    "cpu_cores": os.cpu_count(),
    "gpus": gpus,
    "peak_ram_mb": process_memory_mb(),
    "project_root": str(PROJECT_ROOT),
    "dataset_dir": str(config.DATASET_DIR),
    "dataset_parts": dataset_listing,
    "library_versions": versions,
    "resnet50": {"feature_dim": feature_dim, "seconds_per_image": sec_per_image, "error": weights_error},
    "seed": config.SEED,
    "checks": [{"check": c, "status": s, "detail": d} for c, s, d in checks],
}
report_path = config.RESULTS_DIR / "environment_report.json"
report_path.write_text(json.dumps(report, indent=2))

statuses = [s for _, s, _ in checks]
verdict = ("NOT READY - fix the FAIL items." if "FAIL" in statuses else
           "READY WITH WARNINGS." if "WARN" in statuses else "READY FOR PHASE 2.")
print("\n" + "=" * 78)
print("PHASE 1 RESULT")
print("=" * 78)
for check, status, detail in checks:
    print(f"[{status}] {check:<34} {detail}")
print("\nSaved:", report_path)
print("Saved:", PROJECT_ROOT / "requirements.txt")
print("\nRESULT:", verdict)
print("=" * 78)
