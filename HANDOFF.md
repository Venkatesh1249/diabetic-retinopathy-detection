# Handoff: Diabetic Retinopathy Detection (ResNet-50 + SVM)

Written on 3 December 2026, at the end of Phase 1.

This file lets a new Claude chat, in any account, continue the project without the old chat.
To continue, connect the two folders listed below and say:
**"Read HANDOFF.md and PROJECT_BRIEF.md in the project folder, then continue from Phase 2."**

`PROJECT_BRIEF.md` is the full original project brief (all 13 phases, quality rules, viva preparation). It is the source of truth for what must be built.

---

## 1. Where things stand

| Phase | Status |
|---|---|
| 1. Planning and environment setup | **Done and verified** |
| 2. Dataset inspection and EDA | **Next** |
| 3 to 13 | Not started |

Phase 1 result: 9 checks, 8 passed, 1 warning (no GPU, so the CPU is used), 0 failed.
Evidence: `results/environment_report.json`.

## 2. Folders to connect in the new chat

| Folder on the PC | What it is | Access |
|---|---|---|
| `C:\Users\jaswa\Desktop\diabetic-retinopathy-project` | The project (code, results, models) | Read and write |
| `D:\teaaaamm\final project` | The dataset, on the external drive | Read only. Never modify it. |

The external drive must be plugged in. Its drive letter was `D:` on 3 December 2026. If the letter changes, update `DATASET_DIR` in `src/config.py` or set the `APTOS_DIR` environment variable.

## 3. The dataset as it really is

Location: `D:\teaaaamm\final project\archive`

This is **not** the raw Kaggle competition layout assumed in the brief. It is a copy that is already cut into three labelled parts:

| CSV file | Rows | Image folder |
|---|---|---|
| `train_1.csv` | 2,930 | `train_images/train_images` |
| `valid.csv` | 366 | `val_images/val_images` |
| `test.csv` | 366 | `test_images/test_images` |
| **Total** | **3,662** | |

- Columns are `id_code` and `diagnosis` (the brief says `id`).
- Images are `.png`, named `<id_code>.png`. Sizes vary a lot, from about 819x614 to 3216x2136.
- Quick check on 3 December: every CSV row has an image, no null values, no duplicate ids, 3,662 unique ids in total.
- Quick class counts over all three files: grade 0 = 1,805, grade 1 = 370, grade 2 = 999, grade 3 = 193, grade 4 = 295.
- All three files are labelled, so there is no unlabelled competition test set in this copy.

These are quick counts only. The full verification (corrupt images, duplicate image content, resolutions) is Phase 2.

Folders that are **not** used:
- `D:\teaaaamm\diabetic_retinopathy_project\dataset`: 13 GB of images, no CSV file.
- `D:\teaaaamm\dfg\dataset`: empty.

## 4. How the code is run

Claude cannot type inside VS Code. Claude runs the code in a Linux sandbox on the PC (through the Claude desktop app) that reads and writes the connected folders. The user opens the project folder in VS Code to see the files and results.

Limits of that sandbox, measured on 3 December 2026:
- 2 CPU cores, about 2.9 GB RAM, no GPU.
- Each command can run for at most 180 seconds.
- Background processes do **not** survive between commands, so long jobs must run in resumable pieces that save progress to disk.
- The sandbox is rebuilt for each new chat. Installed libraries and downloaded weights are lost and must be set up again (section 5).

Measured speed: read + resize about 0.14 s per image, ResNet-50 about 0.08 s per image. Feature extraction for all 3,662 images is about 13 minutes in total, so about 600 images per command.

## 5. Rebuilding the environment in a new chat

Connected folders appear in the sandbox under `$HOME/mnt/<folder name>`.

```bash
# 1) Libraries (run each line as its own command; the first can take close to 3 minutes,
#    and if it times out, run it again: the download is cached)
pip install --user tensorflow-cpu
pip install --user scikit-learn joblib streamlit

# 2) ResNet-50 ImageNet weights. The usual host (storage.googleapis.com) is blocked
#    in the sandbox, so take the same file from the Keras team's GitHub release.
mkdir -p $HOME/.keras/models && cd $HOME/.keras/models
curl -sSL --retry 3 -o resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5 \
  https://github.com/keras-team/keras-applications/releases/download/resnet/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5
md5sum resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5
# must print 4d473c1dd8becc155b73f8504c6f6626  (the hash Keras itself expects)

# 3) Verify
cd "$HOME/mnt/diabetic-retinopathy-project"
APTOS_DIR="$HOME/mnt/final project/archive" python3 scripts/phase1_check_environment.py
```

Versions used in Phase 1 (also pinned in `requirements.txt`): Python 3.10.12, TensorFlow 2.22.0, Keras 3.12.4, scikit-learn 1.7.2, NumPy 2.2.6, pandas 2.3.3, OpenCV 5.1.0, Pillow 12.3.0, matplotlib 3.10.9, seaborn 0.13.2, joblib 1.6.0, Streamlit 1.65.0.

Keep these versions the same for the whole project. A saved SVM (`joblib`) and a saved Keras model should be loaded with the versions that created them.

## 6. Files created so far

```
diabetic-retinopathy-project/
  src/config.py                         paths, seed 42, image size 224x224, class names, 70/15/15
  src/utils.py                          set_global_seed, configure_gpu, memory and timer helpers
  scripts/phase1_check_environment.py   the Phase 1 check (safe to run again)
  results/environment_report.json       Phase 1 evidence
  requirements.txt                      pinned library versions
  PROJECT_BRIEF.md                      the original brief
  HANDOFF.md                            this file
  dataset/ features/ models/ notebooks/ app/ tests/ results/graphs/   empty for now
```

Two changes to the folder structure in the brief: a `features/` folder for saved ResNet-50 feature vectors, and a `scripts/` folder for runnable phase scripts.

## 7. Decisions already made

1. **Splitting.** Merge the three CSV files (all are labelled) and make our own stratified 70/15/15 split with seed 42. Do not reuse the existing 80/10/10 cut.
2. **Duplicate images.** APTOS is known to contain the same photo under different ids, sometimes with different labels. Phase 2 hashes the image content. Phase 4 keeps duplicates in the same split so nothing leaks between train and test.
3. **Model selection.** Use macro F1 together with quadratic weighted kappa (grades are ordered, and kappa is the official APTOS metric). Never accuracy alone, and never the test set.
4. **Small classes.** A 15% test set has only about 30 images of the rarest grade, so per-class results get confidence intervals.
5. **Baselines.** The neural-network baseline is a classification head trained on the same frozen ResNet-50 features. Fine-tuning ResNet-50 is not practical on this PC (2 CPU cores, no GPU). A fine-tuned run would need Colab.
6. **Honest result.** A frozen ImageNet ResNet-50 has never seen retinas, so the hybrid may not be the best model. Report whatever the numbers show.
7. **Confidence in the app.** An SVM gives decision scores, not probabilities. Show a confidence value only if calibration on the validation set holds up. Otherwise show a clearly labelled model score.
8. **Feature extraction code.** Do not use Keras `model.predict()` in a loop. On this CPU it re-compiles the network whenever the last batch is smaller, which cost about 50 seconds each time. Call the model through one `tf.function` with a fixed `input_signature`, as `scripts/phase1_check_environment.py` does.

## 8. Still open

- **Python on Windows.** Not checked. To run the scripts or the Streamlit app from the VS Code terminal, Windows needs Python and `pip install -r requirements.txt`. Models are trained with Python 3.10 on Linux, so compatibility with the Windows versions must be tested before the demo (Phase 9 and 10).
- **How the Streamlit app is shown.** Decide in Phase 10: run on the Windows PC, or another way.
- **The earlier Colab notebook** (`00_environment_setup.ipynb`) is no longer used. The project now runs on this PC.

## 9. How the user wants to work

- Claude runs everything and reports the results. The user does not want to execute code step by step.
- One phase at a time. Report the real output of each phase and get a go-ahead before the next one.
- Simple English, suitable for a final-year student.
- Never invent results. Every number in a report must come from code that was actually run.

## 10. Next step: Phase 2

Dataset inspection and exploratory data analysis, as described in `PROJECT_BRIEF.md`:

- Load and merge the three CSV files, show sizes, first and last rows, column types.
- Null values, duplicate ids, image-to-label matching.
- Open every image to find corrupt files, and record resolutions and aspect ratios.
- Hash image content to find duplicate images and conflicting labels.
- Class counts and percentages, class distribution bar chart, sample images from all five grades.
- Save figures to `results/graphs/` and a written summary in simple English.

Reading all 3,662 images takes several commands, so save progress to a file and resume.
