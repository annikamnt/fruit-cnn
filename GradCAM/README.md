# Grad-CAM and Clean Evaluation

This folder extends the fruit-freshness study. It re-scores the six trained models (Original, Swap, Grayscale, Red, Green, Blue) on clean test images and uses Grad-CAM to show which parts of each photo the models rely on. Nothing is retrained, and the original study files (`Models/`, `ColorVariants/`, `Results/`, `Notebook.ipynb`) are only read, never modified.

## Why clean evaluation

The notebook draws the test images from the same `ImageDataGenerator` as the training images, so they are randomly rotated, shifted, sheared, zoomed and flipped every time they are scored. As a result:

- the per-epoch validation curves include augmentation noise;
- the notebook's confusion matrices come from a single random augmented draw of the test set, so they can't be reproduced exactly.

Every result in this folder uses the **160 test images exactly as stored**, with no augmentation:

- 16 classes (8 fruits × fresh/rotten), 10 test images per class;
- the held-out 20% of each class, called "validation" in the notebook and the **test set** here, because nothing was tuned on it.

## Setup

Run everything from this folder in the `fruit-gradcam` conda environment:

```
conda activate fruit-gradcam
cd GradCAM
```

Tested with TensorFlow 2.20, Keras 3.12, pandas 3.1, NumPy 2.4, SciPy 1.17, Matplotlib 3.11 and OpenCV 5.0.

Use this environment rather than base Anaconda. In base Anaconda, importing pandas before TensorFlow fails to load TensorFlow's native runtime.

## Run order

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `gradcam.py` | `Models/`, `ColorVariants/`, `Results/y_preds.csv` | `Heatmaps/{variant}_gradcam.npz`, `Summaries/` |
| 2 | `evaluate_clean.py` | `Models/`, `ColorVariants/`, `Summaries/{variant}_per_image.csv` | `CleanEvaluation/` (`y_preds_clean.csv`, accuracy tables, full confusion matrices) |
| 3 | `plot_overall_accuracy.py` | `CleanEvaluation/y_preds_clean.csv` | `CleanEvaluation/overall_accuracy_clean.png` |
| 3 | `python plot_confusion_subset.py clean` | `CleanEvaluation/y_preds_clean.csv` | `ConfusionMatrices_clean/` |
| 3 | `plot_fruit_by_model.py` | `CleanEvaluation/y_preds_clean.csv` | `FruitResults_clean/` |
| 4 | `plot_model_comparison.py` | `Heatmaps/`, `Models/` | `Figures_clean/*_by_model_gradcam.png` |
| 4 | `plot_size_shortcut.py` | `Heatmaps/`, `Models/` | `Figures_clean/Original_fresh_vs_rotten_background_gradcam.png` |
| 4 | `plot_examples.py` | `Heatmaps/`, `Models/`, `Summaries/` | The remaining `Figures_clean/` figures |

- Steps 3 and 4 can run in any order once steps 1 and 2 are done.
- `plot_examples.py` also holds the plotting helpers that the other step 4 scripts import.
- `plot_examples.py` also rebuilds an older `Figures/` folder of Grad-CAMs made for the augmented-run results. It isn't needed for the clean results; see [Archive](#archive).

## Methods

- **Grad-CAM layer and class.** Grad-CAM is taken at the last convolutional layer, whose output is 12 × 12. Each map is computed for the **true class** and bilinearly upsampled to 128 × 128 using the layer's receptive-field geometry.
- **Every model is explained on its own input.** Each model's Grad-CAM uses its own colour variant of the image, but figures overlay every map on the colour photo so they can be compared.
- **Stored predictions match the clean evaluation.** The probabilities and predictions in `Heatmaps/*.npz` are clean predictions and agree with `CleanEvaluation/y_preds_clean.csv`.
- **Metrics in `FruitResults_clean/`**, per fruit (20 test images: 10 fresh, 10 rotten):
  - 16-class accuracy;
  - fruit recall (right fruit, freshness ignored);
  - rotten recall;
  - fresh recall (specificity, with rotten as the positive class);
  - for pomegranate only, fruit precision.
- **Grad-CAM conclusions come from viewing the maps by eye.** No fruit segmentation is used anywhere in the reported results.

## Contents

| Folder | Contents |
|---|---|
| `CleanEvaluation/` | Clean predictions per model, accuracy by model, fruit and class, and the full confusion matrices |
| `ConfusionMatrices_clean/` | Confusion matrices restricted to selected classes |
| `FruitResults_clean/` | Fruit-by-model overview heatmap and one metrics heatmap per fruit |
| `Figures_clean/` | Grad-CAM figures: six-model comparisons per fruit (`*_by_model_gradcam.png`), the fresh-vs-rotten background figure, and two-model comparisons |
| `Heatmaps/` | Stored Grad-CAMs, predictions and probabilities for all 800 images per model |
| `Summaries/` | Per-image and per-class tables from `gradcam.py`; `evaluate_clean.py` reads the per-image tables |

## Main findings

- **Apple and guava need all three colour channels.** Reduced-colour models are rarely right on these fruits and often rely on the fruit outline or the background. Rotten apples and rotten guavas remain weak even with three channels.
- **Strawberry works with one channel.** Grayscale (20/20) and Green (19/20) are the strongest models, with Grad-CAM evidence on the fruit for both classes.
- **Grape works with one channel.** Blue (18/20) is the strongest model, with evidence on the berries for both classes.
- **Orange works with three channels or Blue alone.** Blue looks at the orange but scores slightly lower (16/20).
- **Pomegranate is only partly solved.** Swap has the best balance of recall and precision, but its evidence for rotten pomegranates is mixed.
- **Banana and jujube have no reliable model.** Rotten bananas and rotten strawberries, and jujubes in general, are photographed small in the frame, and several models read them from the background instead of the fruit.

## Archive

Exploratory work that isn't part of the clean-image results was moved to `GradCAM_archive.zip`, stored outside the repository. It contains:

- Grad-CAMs made for the augmented-run results;
- the augmented confusion matrices;
- a retraining seed study;
- padding, fruit-size, JPEG, robustness and shrink-test checks, with their outputs;
- review notes.
