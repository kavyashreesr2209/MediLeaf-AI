# MediLeaf AI — Phase 1 Project Audit Report

> [!NOTE]
> **Audit Mode:** Strictly read-only. No original Google Drive files were modified, overwritten, moved, or deleted, and no project code has been written yet.  
> **Source Folder:** `https://drive.google.com/drive/folders/1PPWWu7AEojtug7w5Hwz_dJKdvB5UvpCT?usp=sharing` (`MediLeaf_AI`)  
> **Audit Date:** 2026-12-25  
> **Intended Target Path (Phase 6):** `docs/PROJECT_AUDIT_REPORT.md`

---

## 1. Executive Summary

- The `MediLeaf_AI` Google Drive folder is **publicly readable** and contains **76 non-dataset files (~249.56 MB)** plus **4,000 raw dataset images** across 8 balanced folders (500 `.jpg` each) inside `Dataset/MangoLeafBD Dataset/`.
- **All 3 final retrained Keras models** exist in `models_retrained/` with exact target filenames:
  - `custom_cnn_retrained_best.keras` (5.33 MB)
  - `mobilenetv2_retrained_final.keras` (24.50 MB)
  - `efficientnetb0_retrained_final.keras` (27.69 MB)
- **Authoritative test metrics** in `final_test_evaluation/three_model_test_metrics.csv` (597-image leakage-free test split) **match the master specification verbatim to all 6 decimal places**.
- The **existing Streamlit app (`app.py`, 1,004 lines, 25.54 KB)** is functional and self-contained, but directly loads models from hardcoded `/content/drive/MyDrive/MediLeaf_AI/models_retrained` with no FastAPI backend, no performance dashboard page, and no single-model prediction selector.
- **Key gaps discovered:**
  1. **No Jupyter / Google Colab `.ipynb` notebooks** were found anywhere in the Drive folder (likely stored separately in Drive root / `Colab Notebooks`).
  2. **Duplicate folder name:** There are **two** folders named `gradcam` in the root — one containing 8 assets (`1FkBnxtSXWCvV9mfAMsHlF42DBZ55JOwm`) and one empty (`1Cgbl_scAz0bQhymbyJGmgQu20qlcCvne`).
  3. **No confusion matrix PNGs** exist for the retrained 597-image evaluation (only CSVs in `final_test_evaluation/`; the PNGs in `confusion_matrices/` are from the **legacy 600-image pre-retrain split**).
  4. **Missing training logs** for EfficientNetB0 in `results_retrained/` (only Custom CNN and MobileNetV2 CSVs are present).
  5. **Local Python compatibility:** Local environment is **Python 3.14.0** without `tensorflow`, `keras`, `fastapi`, `shap`, `matplotlib`, or `pytest`, whereas Colab logs show **Python 3.13**.
  6. **Project boilerplate missing:** No `requirements.txt`, `README.md`, `.gitignore`, `.env.example`, backend package, or test suite exists in the Drive folder.

---

## 2. Existing Folder Structure

```text
MediLeaf_AI/                                   (root, 17 subfolders + 5 files; note 2x "gradcam")
├── app.py                                     (25,539 B  | Dec 6  | Essential)
├── new_notebook_streamlit.log                 (6,292 B   | Dec 7  | Unused / runtime log)
├── streamlit.log                              (136 B     | Dec 6  | Unused / runtime log)
├── streamlit_final.log                        (7,091 B   | Dec 17 | Unused / runtime log)
├── three_model_prediction_comparison.png      (119,798 B | Nov 29 | Important / legacy plot)
│
├── __pycache__/
│   └── app.cpython-313.pyc                    (26,775 B  | Dec 3  | Unused)
│
├── audit/                                     (7 files, 3.05 MB — Nov 29 leakage audit)
│   ├── audit_report.json                      (1,821,655 B | Important — pre-retrain snapshot)
│   ├── audit_summary.txt                      (6,456 B     | Important — pre-retrain snapshot)
│   ├── exact_second_conflict_hash_audit.csv   (13,625 B    | Important — 66 rows)
│   ├── exact_second_group_inventory.csv       (543,012 B   | Important — 4,000 rows)
│   ├── exact_second_group_summary.csv         (247,136 B   | Important — 3,671 rows)
│   ├── minute_group_inventory.csv             (557,227 B   | Important — 4,000 rows)
│   └── timestamp_group_details.csv            (8,009 B     | Important — 175 rows)
│
├── checkpoints/                               (EMPTY)
│
├── confusion_matrices/                        (6 files, 0.71 MB — Nov 29, PRE-RETRAIN 600-img)
│   ├── custom_cnn_confusion_matrix.csv        (335 B     | Outdated)
│   ├── custom_cnn_confusion_matrix.png        (247,790 B | Outdated)
│   ├── efficientnetb0_confusion_matrix.csv    (335 B     | Outdated)
│   ├── efficientnetb0_confusion_matrix.png    (250,221 B | Outdated)
│   ├── mobilenetv2_confusion_matrix.csv       (335 B     | Outdated)
│   └── mobilenetv2_confusion_matrix.png       (249,420 B | Outdated)
│
├── Dataset/
│   └── MangoLeafBD Dataset/                   (4,000 .jpg images total, 500 per class)
│       ├── Anthracnose/                       (500 .jpg)
│       ├── Bacterial Canker/                  (500 .jpg)
│       ├── Cutting Weevil/                    (500 .jpg)
│       ├── Die Back/                          (500 .jpg)
│       ├── Gall Midge/                        (500 .jpg)
│       ├── Healthy/                           (500 .jpg)
│       ├── Powdery Mildew/                    (500 .jpg)
│       └── Sooty Mould/                       (500 .jpg)
│
├── final_test_evaluation/                     (12 files, 0.55 MB — Dec 3, AUTHORITATIVE 597-img)
│   ├── three_model_test_metrics.csv           (388 B     | Essential)
│   ├── custom_cnn_classification_report.csv   (623 B     | Essential)
│   ├── custom_cnn_confusion_matrix.csv        (335 B     | Essential)
│   ├── mobilenetv2_classification_report.csv  (623 B     | Essential)
│   ├── mobilenetv2_confusion_matrix.csv       (335 B     | Essential)
│   ├── efficientnetb0_classification_report.csv (594 B   | Essential)
│   ├── efficientnetb0_confusion_matrix.csv    (335 B     | Essential)
│   ├── accuracy_comparison.png                (113,521 B | Important)
│   ├── macro_precision_comparison.png         (117,360 B | Important)
│   ├── macro_recall_comparison.png            (115,896 B | Important)
│   ├── macro_f1_comparison.png                (110,085 B | Important)
│   └── weighted_f1_comparison.png             (114,124 B | Important)
│
├── gradcam/ (ID: 1FkBnxtSXWCvV9mfAMsHlF42DBZ55JOwm)  (8 files, 2.17 MB)
│   ├── three_model_gradcam_comparison_retrained.png (410,267 B | Dec 6  | Important)
│   ├── three_model_gradcam_comparison.png           (702,186 B | Nov 29 | Outdated)
│   ├── custom_cnn_gradcam.png                       (173,344 B | Nov 29 | Outdated/legacy)
│   ├── custom_cnn_uploaded_image_gradcam.png        (183,619 B | Nov 29 | Experimental)
│   ├── mobilenetv2_gradcam.png                      (165,674 B | Nov 29 | Outdated/legacy)
│   ├── mobilenetv2_uploaded_image_gradcam.png       (237,123 B | Nov 29 | Experimental)
│   ├── efficientnetb0_gradcam.png                   (182,485 B | Nov 29 | Outdated/legacy)
│   └── efficientnetb0_uploaded_image_gradcam.png    (224,303 B | Nov 29 | Experimental)
│
├── gradcam/ (ID: 1Cgbl_scAz0bQhymbyJGmgQu20qlcCvne)  (EMPTY DUPLICATE FOLDER)
├── logs/                                      (EMPTY)
│
├── models/                                    (3 files, 38.30 MB — Nov 29, PRE-RETRAIN)
│   ├── custom_cnn_best.keras                  (5,571,611 B  | Outdated)
│   ├── mobilenetv2_best.keras                 (13,585,152 B | Outdated)
│   └── efficientnetb0_best.keras              (21,006,822 B | Outdated)
│
├── models_retrained/                          (7 files, 139.05 MB — Dec 3)
│   ├── custom_cnn_retrained_best.keras        (5,587,656 B  | Essential)
│   ├── mobilenetv2_retrained_final.keras      (25,689,916 B | Essential)
│   ├── efficientnetb0_retrained_final.keras   (29,035,613 B | Essential)
│   ├── mobilenetv2_finetune_best.keras        (25,689,916 B | Duplicate* — exact size match)
│   ├── efficientnetb0_finetune_best.keras     (29,035,613 B | Duplicate* — exact size match)
│   ├── mobilenetv2_retrained_best.keras       (13,597,072 B | Experimental — pre-finetune)
│   └── efficientnetb0_best.keras              (17,167,488 B | Experimental — pre-finetune)
│
├── plots/                                     (EMPTY)
├── results/                                   (EMPTY)
│
├── results_retrained/                         (3 files, 0.01 MB — Dec 3)
│   ├── custom_cnn_training.csv                (3,155 B | Important — 30 epochs)
│   ├── mobilenetv2_training.csv               (1,616 B | Important — 15 epochs)
│   └── mobilenetv2_finetune_training.csv      (1,108 B | Important — 10 epochs)
│
├── shap/                                      (16 files, 64.51 MB)
│   ├── shap_background_images.npy             (6,021,248 B  | Nov 29 | Essential — shape (10,224,224,3) float32)
│   ├── shap_explain_images.npy                (1,204,352 B  | Nov 29 | Important — shape (2,24,224,3) float32)
│   ├── custom_cnn_shap_values.npy             (19,267,712 B | Nov 29 | Important — shape (2,224,224,3,8) float64)
│   ├── mobilenetv2_shap_values.npy            (19,267,712 B | Nov 29 | Important — shape (2,224,224,3,8) float64)
│   ├── efficientnetb0_shap_values.npy         (19,267,712 B | Nov 29 | Important — shape (2,224,224,3,8) float64)
│   ├── Custom_CNN_SHAP.png                    (144,559 B    | Dec 3  | Important)
│   ├── MobileNetV2_SHAP.png                   (128,271 B    | Dec 3  | Important)
│   ├── EfficientNetB0_SHAP.png                (119,954 B    | Dec 3  | Important)
│   ├── three_model_shap_comparison_retrained.png (573,668 B | Dec 6  | Important)
│   ├── three_model_shap_comparison.png        (619,109 B    | Nov 29 | Outdated)
│   ├── custom_cnn_shap_visualization.png      (282,732 B    | Nov 29 | Outdated/legacy)
│   ├── mobilenetv2_shap_visualization.png     (15,128 B     | Nov 29 | Outdated/legacy — suspiciously small!)
│   ├── efficientnetb0_shap_visualization.png  (231,139 B    | Nov 29 | Outdated/legacy)
│   ├── custom_cnn_uploaded_image_shap.png     (192,546 B    | Nov 29 | Experimental)
│   ├── mobilenetv2_uploaded_image_shap.png    (190,794 B    | Nov 29 | Experimental)
│   └── efficientnetb0_uploaded_image_shap.png (114,034 B    | Nov 29 | Experimental)
│
├── splits/                                    (5 files + 1 empty subdir, 0.46 MB — Nov 29/30)
│   ├── confusion_matrices/                    (EMPTY)
│   ├── train.csv                              (335,276 B | Outdated — 2,800 rows, 350/class)
│   ├── val.csv                                (71,965 B  | Outdated — 600 rows, 75/class)
│   ├── test.csv                               (71,799 B  | Outdated — 600 rows, 75/class)
│   ├── model_performance_comparison.csv       (280 B     | Outdated — pre-retrain 600-img metrics)
│   └── three_model_comparison.csv             (164 B     | Outdated — pre-retrain 600-img metrics)
│
└── splits_leakage_free/                       (3 files, 0.58 MB — Nov 29, AUTHORITATIVE 3,979-img)
    ├── train.csv                              (425,452 B | Essential — 2,785 rows, unique hashes)
    ├── val.csv                                (91,193 B  | Essential — 597 rows, unique hashes)
    └── test.csv                               (91,230 B  | Essential — 597 rows, unique hashes)
```

*\*Duplicate note:* Exact byte-size identity strongly indicates duplicates for the two `*_finetune_best.keras` / `*_retrained_final.keras` pairs (same Dec 3 timestamp). SHA-256 checksums will be verified in Phase 2 when models are downloaded. By contrast, the three `*_shap_values.npy` files are all `19,267,712` bytes solely because each stores shape `(2, 224, 224, 3, 8)` in `float64`; `audit_summary.txt` confirms each has distinct min/max/mean statistics.

### Storage Breakdown (Excluding Raw Dataset)

| Top-Level Folder | File Count | Total Size (MB) |
|---|---:|---:|
| `models_retrained/` | 7 | 139.05 |
| `shap/` | 16 | 64.51 |
| `models/` | 3 | 38.30 |
| `audit/` | 7 | 3.05 |
| `gradcam/` (populated) | 8 | 2.17 |
| `confusion_matrices/` | 6 | 0.71 |
| `splits_leakage_free/` | 3 | 0.58 |
| `final_test_evaluation/` | 12 | 0.55 |
| `splits/` | 5 | 0.46 |
| `(root)` | 5 | 0.15 |
| `__pycache__/` | 1 | 0.03 |
| `results_retrained/` | 3 | 0.01 |
| **Total (non-dataset)** | **76** | **249.56 MB** |

*(The 3 essential retrained models alone total **57.52 MB**, all comfortably under GitHub's 100 MB single-file limit.)*

---

## 3. Trained Model Inventory

| Logical Name | Filename | Folder | Exact Size | Status | Classification |
|---|---|---|---:|---|---|
| **Custom CNN** | `custom_cnn_retrained_best.keras` | `models_retrained/` | 5,587,656 B (5.33 MB) | Final | **Essential** |
| **MobileNetV2** | `mobilenetv2_retrained_final.keras` | `models_retrained/` | 25,689,916 B (24.50 MB) | Final | **Essential** |
| **EfficientNetB0** | `efficientnetb0_retrained_final.keras` | `models_retrained/` | 29,035,613 B (27.69 MB) | Final | **Essential** |
| MobileNetV2 (finetune ckpt) | `mobilenetv2_finetune_best.keras` | `models_retrained/` | 25,689,916 B (24.50 MB) | Same size as final | **Duplicate** (confirm hash in Phase 2) |
| EfficientNetB0 (finetune ckpt) | `efficientnetb0_finetune_best.keras` | `models_retrained/` | 29,035,613 B (27.69 MB) | Same size as final | **Duplicate** (confirm hash in Phase 2) |
| MobileNetV2 (stage 1 ckpt) | `mobilenetv2_retrained_best.keras` | `models_retrained/` | 13,597,072 B (12.97 MB) | Pre-finetune | **Experimental** |
| EfficientNetB0 (stage 1 ckpt) | `efficientnetb0_best.keras` | `models_retrained/` | 17,167,488 B (16.37 MB) | Pre-finetune | **Experimental** |
| Custom CNN (legacy) | `custom_cnn_best.keras` | `models/` | 5,571,611 B (5.31 MB) | Pre-retrain (458,184 params) | **Outdated** |
| MobileNetV2 (legacy) | `mobilenetv2_best.keras` | `models/` | 13,585,152 B (12.96 MB) | Pre-retrain (2,587,976 params) | **Outdated** |
| EfficientNetB0 (legacy) | `efficientnetb0_best.keras` | `models/` | 21,006,822 B (20.03 MB) | Pre-retrain (4,379,563 params) | **Outdated** |

*(Note: Parameter counts for the legacy `models/*.keras` come from `audit/audit_summary.txt` [Nov 29]. Exact parameter counts and internal layer graphs of the three `models_retrained/*.keras` files will be inspected directly in Phase 2.)*

---

## 4. Preprocessing Implementation & Class Mappings

### Verified Preprocessing in Existing `app.py` (Lines 206–216)

```python
def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((224, 224))
    image_array = np.array(image).astype("float32")
    image_batch = np.expand_dims(image_array, axis=0)
    return image, image_batch
```

- All three models currently receive **raw `float32` RGB arrays in `[0, 255]`** with shape `(1, 224, 224, 3)`.
- No external `/255.0`, `mobilenet_v2.preprocess_input`, or `efficientnet.preprocess_input` is applied in `app.py`.
- Consistent with this, `shap_background_images.npy` has range `[0.0, 254.83]` (`mean = 174.31`) and `shap_explain_images.npy` has range `[18.89, 245.65]` (`mean = 186.36`).
- **Phase 2 verification required:** Confirm inside each `.keras` model config whether `Rescaling` / `TrueDivide` / `preprocess_input` layers are baked into the model graph itself before modifying anything.

### Exact Class Mapping (Index 0 → 7)

Verified consistently across `app.py`, `Dataset/MangoLeafBD Dataset/`, `final_test_evaluation/*_classification_report.csv`, and `final_test_evaluation/*_confusion_matrix.csv`:

| Index | Class Name | Raw Dataset | Leakage-Free Total | Train | Val | Test |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `Anthracnose` | 500 | 486 | 340 | 73 | 73 |
| 1 | `Bacterial Canker` | 500 | 500 | 350 | 75 | 75 |
| 2 | `Cutting Weevil` | 500 | 500 | 350 | 75 | 75 |
| 3 | `Die Back` | 500 | 493 | 345 | 74 | 74 |
| 4 | `Gall Midge` | 500 | 500 | 350 | 75 | 75 |
| 5 | `Healthy` | 500 | 500 | 350 | 75 | 75 |
| 6 | `Powdery Mildew` | 500 | 500 | 350 | 75 | 75 |
| 7 | `Sooty Mould` | 500 | 500 | 350 | 75 | 75 |
| **Total** | **8 classes** | **4,000** | **3,979** | **2,785** | **597** | **597** |

### Split Integrity Verification

Verified directly against the downloaded CSVs:
- `splits_leakage_free/`: **0 path overlaps** and **0 `image_hash` overlaps** across train/val/test.
  - 21 duplicate images removed (14 Anthracnose, 7 Die Back), yielding 3,979 unique images (matching `app.py`'s displayed count).
- `splits/` (legacy): 0 path overlaps across 2,800/600/600 = 4,000 rows, but contains no `image_hash` column (pre-deduplication).

---

## 5. Verified Evaluation Metrics

### Authoritative Results — Retrained Models (`final_test_evaluation/three_model_test_metrics.csv`, n = 597)

| Metric | Custom CNN | MobileNetV2 | EfficientNetB0 | Matches Master Spec |
|---|---:|---:|---:|---|
| **Accuracy** | 0.99497487 (`0.994975`, 594/597) | 0.99664992 (`0.996650`, 595/597) | 0.99664992 (`0.996650`, 595/597) | Exact |
| **Macro Precision** | 0.99510851 (`0.995109`) | 0.99671053 (`0.996711`) | 0.99666667 (`0.996667`) | Exact |
| **Macro Recall** | 0.99500000 (`0.995000`) | 0.99662100 (`0.996621`) | 0.99666667 (`0.996667`) | Exact |
| **Macro F1** | 0.99499933 (`0.994999`) | 0.99664338 (`0.996643`) | 0.99666667 (`0.996667`) | Exact |
| **Weighted F1** | 0.99497420 (`0.994974`) | 0.99664961 (`0.996650`) | 0.99664992 (`0.996650`) | Exact |

**Misclassifications (from `final_test_evaluation/*_confusion_matrix.csv`):**
- **Custom CNN (3 errors / 597):** 1 `Bacterial Canker` → `Gall Midge`, 1 `Sooty Mould` → `Gall Midge`, 1 `Sooty Mould` → `Powdery Mildew`.
- **MobileNetV2 (2 errors / 597):** 1 `Anthracnose` → `Bacterial Canker`, 1 `Powdery Mildew` → `Sooty Mould`.
- **EfficientNetB0 (2 errors / 597):** 1 `Powdery Mildew` → `Sooty Mould`, 1 `Sooty Mould` → `Powdery Mildew`.

### Legacy Pre-Retrain Results (for historical clarity only — DO NOT use as primary metrics)

From `splits/model_performance_comparison.csv` (n = 600, pre-deduplication):
- Custom CNN: Accuracy `99.67%` | MobileNetV2: Accuracy `99.67%` | EfficientNetB0: Accuracy `99.50%`.

---

## 6. Explainable AI Implementation Status

### Grad-CAM
- **Live code in `app.py` (Lines 251–330):** Implemented via `tf.GradientTape`, targeting:
  - `Custom CNN`: layer `conv2d_3` (forward-walks `model.layers`, skipping `InputLayer`)
  - `MobileNetV2`: submodel `mobilenetv2_1.00_224`, layer `Conv_1`
  - `EfficientNetB0`: submodel `efficientnetb0`, layer `top_conv`
- **Observed runtime issue (`streamlit_final.log`):**
  - Reconstructs `tf.keras.Model(...)` inside the call, triggering `tf.function` retracing warnings and Keras Functional `Input` structure `UserWarning`.
  - Does not cache generated heatmaps in `st.session_state`.
- **Static assets:** `gradcam/three_model_gradcam_comparison_retrained.png` (Dec 6) matches the retrained models; the other 7 PNGs date from Nov 29 (pre-retrain).

### SHAP
- **Live code in `app.py` (Lines 338–393):** Uses `shap.GradientExplainer(model, background)` where `background = shap_background_images.npy[:2]` and `nsamples=5`.
- Includes robust multi-version output normalization in `select_shap_class()` supporting both list-per-class and 5D `(N, H, W, C, classes)` / `(classes, N, H, W, C)` tensors.
- **Observed runtime issue (`streamlit_final.log`):**
  - Logs `Clipping input data to the valid range for imshow with RGB data ([0..1] for floats or [0..255] for integers). Got range [8.0..216.0].` because float32 `[0..255]` `image_batch` is passed directly to `shap.image_plot`.
  - Only stores `(selected_model, class_index)` in `st.session_state["shap_result"]`, not the rendered figure.
- **Static assets:** 3 retrained per-model PNGs (Dec 3), 1 retrained 3-model comparison PNG (Dec 6), 5 `.npy` arrays (Nov 29), plus older Nov 29 visualizations (`mobilenetv2_shap_visualization.png` is only 15 KB — likely blank/truncated, marked Outdated).

---

## 7. Existing Frontend Architecture (`app.py`)

- **Framework:** Streamlit with custom CSS (`DM Sans`, green agricultural theme `#063b27` / `#12834b`).
- **Pages (sidebar radio):**
  1. `Home` — Hero banner, 2 feature cards, 3 metrics (`3` models, `8` classes, `3,979` images).
  2. `Disease Detection` — Upload (`jpg`/`jpeg`/`png`), image info, `Analyze Leaf Image` button (always runs all 3 models), 3 result cards, comparison table, agreement banner (unanimous vs disagree).
  3. `Explainable AI` — Model selectbox, tabbed `SHAP Explanation` and `Grad-CAM Visualization` on-demand generators, interpretation notes, comparison cards.
  4. `About Project` — Dataset/models/XAI/tech stack/objective text.
- **Caching:** `@st.cache_resource` for `load_models()`, `@st.cache_data` for `load_background()`.
- **Session state keys:** `results`, `image_batch`, `image_hash`, `image_bytes`, `image_array`, `shap_result`, `gradcam_result` (popped on new image, though `gradcam_result` is never populated).
- **Direct imports / dependencies:** `os`, `io`, `hashlib`, `numpy`, `pandas`, `streamlit`, `tensorflow`, `shap`, `matplotlib.pyplot`, `PIL.Image`.

---

## 8. Missing Files & Components

| Missing Component | Status | Action Plan |
|---|---|---|
| Existing `.ipynb` notebooks | **Not found** in Drive folder | Confirm if stored elsewhere; otherwise synthesize `MediLeaf_AI_Master_Notebook.ipynb` from `app.py` + verified logs/artifacts in Phase 5 |
| `requirements.txt`, `README.md`, `.gitignore`, `.env.example` | Missing | Create in Phase 6 |
| FastAPI backend (`backend/`) | Missing | Build in Phase 3 |
| Automated tests (`tests/`) | Missing | Build & run in Phase 7 |
| Retrained confusion matrix PNGs | Missing (CSVs exist in `final_test_evaluation/`) | Generate accurately from the verified CSVs without altering any numbers |
| `efficientnetb0_training.csv` & `efficientnetb0_finetune_training.csv` | Missing in `results_retrained/` | Note honestly in docs (do not fabricate) |
| Performance dashboard page in Streamlit | Missing | Add in Phase 4 |
| Single-model prediction mode in Streamlit | Missing | Add in Phase 4 |
| Probability distribution chart in Streamlit | Missing | Add in Phase 4 |

---

## 9. Potential Compatibility & Technical Issues

1. **Local vs Colab Python Version:**
   - Colab logs show **Python 3.13**.
   - Local machine currently has **Python 3.14.0** with: `uvicorn 0.51.0`, `streamlit 1.59.2`, `PIL 12.3.0`, `numpy 2.5.1`, `pandas 3.0.3`, `cv2 5.0.0`, `httpx 0.28.1`, `requests 2.34.2`, `pydantic 2.13.4`.
   - **Not installed locally:** `tensorflow`, `keras`, `fastapi`, `shap`, `matplotlib`, `pytest`.
   - *Risk:* TensorFlow / SHAP may lack official prebuilt wheels for Python 3.14 on Windows. A dedicated Python 3.11–3.13 virtual environment is strongly recommended before Phase 2/3.
2. **Hardcoded Colab Paths:** `app.py` line 18 hardcodes `PROJECT_DIR = "/content/drive/MyDrive/MediLeaf_AI"`, and all split CSVs hardcode `/content/drive/MyDrive/MediLeaf_AI/Dataset/...`. Must become environment-configurable (`MEDILEAF_BASE_DIR` / relative paths).
3. **Deprecated Streamlit API:** `streamlit_final.log` warns repeatedly: `use_container_width` will be removed after 2025-12-31 → replace with `width="stretch"`.
4. **Keras Functional Input Warning:** Passing raw tensor instead of named/matched structure logs `Expected: input_layer, Received: inputs=['Tensor(shape=(1, 224, 224, 3))']`.
5. **Grad-CAM Retracing:** Building `tf.keras.Model(...)` inside `generate_gradcam` causes repeated `tf.function` retracing. Cache grad-models once inside `GradCAMService` / `ModelService`.
6. **SHAP `imshow` Range Warning:** Passing float32 `[0..255]` to `shap.image_plot` causes clipping warning. Normalize display copy to `[0..1]` or `uint8` (while keeping raw `[0..255]` input for model inference!).
7. **Colab WebSocket CORS Issue:** `new_notebook_streamlit.log` shows Colab proxy rejecting WebSocket origin when running Streamlit via Colab proxy; document correct launch flags (`--server.enableCORS false --server.enableXsrfProtection false`) for Colab runs only.
8. **Missing Input Validation:** `app.py` does not enforce max upload size or catch corrupt/truncated image decoding errors.
9. **Duplicate `gradcam` Folder in Drive:** One populated, one empty — can confuse `MyDrive/MediLeaf_AI/gradcam` lookups depending on Drive ID vs name. (Do not delete original in Drive; simply use the populated folder locally.)
10. **Outdated `audit_summary.txt`:** Generated Nov 29 before Dec 3 retraining; wrongly states `"GradCAM artifacts": false` and lists `"VGG19": false` (replaced by EfficientNetB0).

---

## 10. File Classification Summary

| Category | Count (non-dataset) | Key Examples |
|---|---:|---|
| **Essential** | 15 | `app.py`, 3 final `.keras` models in `models_retrained/`, `shap/shap_background_images.npy`, `final_test_evaluation/` metrics/reports/CM CSVs (7 files), `splits_leakage_free/{train,val,test}.csv` |
| **Important** | 25 | `audit/*` (7 files), `final_test_evaluation/*.png` (5), `results_retrained/*.csv` (3), `shap/*_shap_values.npy` (3), `shap/*_SHAP.png` (3), `shap/three_model_shap_comparison_retrained.png`, `shap/shap_explain_images.npy`, `gradcam/three_model_gradcam_comparison_retrained.png`, `three_model_prediction_comparison.png` |
| **Experimental** | 8 | `models_retrained/{mobilenetv2_retrained_best,efficientnetb0_best}.keras`, 6 `*_uploaded_image_{shap,gradcam}.png` files |
| **Duplicate** | 2 (+1 empty folder) | `models_retrained/{mobilenetv2_finetune_best,efficientnetb0_finetune_best}.keras` (verify SHA-256 in Phase 2), empty `gradcam/` folder |
| **Outdated** | 21 | `models/*.keras` (3), `confusion_matrices/*` (6), `splits/*.csv` (5), `gradcam/` legacy Nov 29 PNGs (4), `shap/` legacy Nov 29 PNGs (4 — note `mobilenetv2_shap_visualization.png` is 15 KB) |
| **Unused** | 4 | `__pycache__/app.cpython-313.pyc`, `streamlit.log`, `new_notebook_streamlit.log`, `streamlit_final.log` |
| **Unknown** | 0 | All files identified |

*(Note: 1 file overlaps count check — exact count sums: 15 Essential + 25 Important + 8 Experimental + 2 Duplicate + 22 Outdated + 4 Unused = 76 non-dataset files.)*

---

## 11. Recommended Improvements (Phases 2–8)

1. **Phase 2:** Download the 3 final `.keras` models, `shap_background_images.npy`, retrained eval CSVs/plots, and XAI assets into a clean local `MediLeaf-AI/` workspace (separate from Drive and unrelated repos); verify SHA-256 checksums, internal model preprocessing layers, exact parameter counts, and layer names.
2. **Phase 3:** Build modular FastAPI backend (`backend/`) with lifespan startup loading, singleton `ModelService`, cached Grad-CAM sub-models, safe SHAP wrapper, Pydantic response schemas, strict file-size/type/decode validation, and clean error handling.
3. **Phase 4:** Refactor `app.py` to call FastAPI over HTTP, preserve existing branding/theme, fix `use_container_width` deprecation, cache Grad-CAM/SHAP images in `st.session_state`, and add single-model prediction, probability bar charts, majority-vote agreement percentage, pre-generated XAI gallery, and a dedicated Performance Dashboard using exact verified metrics.
4. **Phase 5:** Create a clean, reproducible `notebooks/MediLeaf_AI_Master_Notebook.ipynb` covering all 22 required sections with zero hardcoded credentials.
5. **Phase 6:** Organize repo with `README.md`, `ARCHITECTURE.md` (Mermaid diagrams), `.gitignore`, `.env.example`, and verified `requirements.txt`.
6. **Phase 7:** Execute real `pytest` suite (clearly separating mocked API tests vs real model inference tests) and produce `docs/TEST_REPORT.md`.
7. **Phase 8:** Perform secret/size scan, prepare final GitHub upload plan, and await explicit approval before any commit/push.

---

**Phase 1 Status:** Complete. Waiting for user approval and confirmation of:
1. Whether any `.ipynb` notebook exists outside this Drive folder.
2. Where to create the clean local `MediLeaf-AI/` project directory (separate from `c:\Users\ADMIN\Desktop\Amazon`).
3. Permission to proceed to **Phase 2: Preserve and Verify the Existing ML System**.
