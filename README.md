# American Sign Language (ASL) Gesture Classification with PyTorch

An end-to-end computer vision pipeline that classifies 26 American Sign Language (A–Z) hand gestures using bounding-box cropping, spatial data augmentation, and transfer learning in PyTorch.

## Key Results

| Model Architecture | Peak Validation Accuracy | Hold-Out Test Accuracy | Weighted F1 (Test) |
| :--- | :---: | :---: | :---: |
| Custom 4-Layer CNN (`ASLConvNet`, from scratch) | 48.61% | — | — |
| **Fine-Tuned ResNet-18 (Transfer Learning)** | **89.58%** | **83.33%** | **83.94%** |

* **ResNet-18 Hold-Out Test Metrics:**
  * **Overall Accuracy:** `83.33%`
  * **Macro Average:** Precision `81.03%` | Recall `77.63%` | F1-Score `77.06%`
  * **Weighted Average:** Precision `88.52%` | Recall `83.33%` | F1-Score `83.94%`
* **Takeaway:** With ~58 training images per class (`1,512` train / `144` validation / `72` test), training a 4-layer CNN from scratch plateaued at `48.61%` validation accuracy. Fine-tuning an ImageNet pre-trained ResNet-18 with early stopping increased validation accuracy by **+40.97 percentage points**.

## Pipeline Overview

1. **Exploratory Data Analysis & Data Quality**
   * Programmatically assigned column headers (`filename, xmin, ymin, xmax, ymax, class`) to headerless annotation CSVs to prevent row loss.
   * Validated all bounding boxes (`0` negative coordinates, `0` inverted bounds, `0` zero-area boxes).
   * Analyzed class balance across all 26 letters (`39–78` images/class) and bounding-box dimensions (mean `222.5 × 211.3 px`).
2. **Custom PyTorch Dataset & Preprocessing**
   * Implemented an on-the-fly `ASLDataset` class that crops each hand region from its bounding box, resizes to `128×128`, and normalizes pixel values to `[0, 1]`.
   * Applied training-only augmentations (`RandomRotation(±15°)`, `RandomAffine` with `±10%` translation and `0.9–1.1x` scaling, and `ColorJitter` with `±20%` brightness/contrast) while keeping validation and test splits untouched.
3. **Model Architecture & Training**
   * **Baseline:** 4-block custom CNN (`Conv2d → BatchNorm → ReLU → MaxPool`) with Global Average Pooling.
   * **Final Model:** Pre-trained `ResNet-18` with a replaced 26-class linear head, fine-tuned on GPU using Adam (`lr=1e-4`), Cross-Entropy Loss, validation checkpointing, and early stopping (patience = 5; best checkpoint at Epoch 16, stopped at Epoch 21).
4. **Error Analysis**
   * Evaluated a `26×26` confusion matrix on the unseen test set. Most misclassifications occurred between physically similar hand shapes (`V` vs. `W`, `M` vs. `N`/`T`, and `K` vs. `V`), where subtle finger or thumb positions are sensitive to lighting and angle.

## Tech Stack

`Python` • `PyTorch` • `Torchvision` • `OpenCV` • `Pillow` • `Pandas` • `NumPy` • `Matplotlib` • `Seaborn`

## Repository Structure

```text
├── notebooks/
│   └── asl_gesture_classification.ipynb
├── assets/
│   ├── eda_distributions.png
│   ├── augmentations.png
│   └── confusion_matrix.png
└── README.md
```

## How to Run

1. Place the ASL dataset folders (`train/`, `valid/`, `test/`, each containing images and `_annotations.csv`) in the project root.
2. Install dependencies:
   ```bash
   pip install torch torchvision pandas numpy matplotlib seaborn pillow opencv-python
   ```
3. Run `notebooks/asl_gesture_classification.ipynb` (GPU recommended).

## Future Improvements

* Expand per-class training volume beyond ~58 samples to improve generalization on fine-grained gestures.
* Extend to video/sequence modeling (CNN + LSTM/Transformer) to classify dynamic ASL signs (e.g., `J`, `Z`).
