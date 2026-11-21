"""Re-score the six trained models on the clean (un-augmented) validation images. No retraining.

The saved models (Models/cnn_{variant}.keras) predict the 160 validation images exactly as stored on disk, with no
augmentation. Outputs go to GradCAM/CleanEvaluation/:
- y_preds_clean.csv: same layout as Results/y_preds.csv (row = validation image in flow_from_directory order)
- accuracy_by_variant.csv: 16-class accuracy, freshness accuracy, fresh and rotten recall; augmented vs clean
- accuracy_by_fruit.csv: per fruit and variant, correct of 20 and freshness recall; augmented vs clean
- class_correct.csv: correct of 10 per class and variant; augmented vs clean
- confusion_matrices_clean.png: full 16 x 16 matrices, laid out like Results/confusion_matrices.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import keras
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from gradcam import (MODEL_DIR, REPO_DIR, SUMMARY_DIR, VARIANTS, Y_PREDS_PATH, get_class_names, list_images,
                     load_images)
from plot_confusion_subset import COLOR_MAP, TEXT_ON_DARK_CELLS, TEXT_ON_LIGHT_CELLS

OUTPUT_DIR = os.path.join(REPO_DIR, "GradCAM", "CleanEvaluation")
CLEAN_PREDS_PATH = os.path.join(OUTPUT_DIR, "y_preds_clean.csv")
SHORT_NAMES = [f"{status}_{fruit}" for status in ("f", "r")
               for fruit in ("app", "ban", "gra", "gua", "juj", "ora", "pom", "str")]
DPI = 300


def predict_clean(class_names):
    columns = {}
    for variant in VARIANTS:
        image_table = list_images(variant, class_names)
        image_table = image_table[image_table["split"] == "validation"].reset_index(drop = True)
        images = load_images(variant, image_table)
        model = keras.models.load_model(os.path.join(MODEL_DIR, f"cnn_{variant}.keras"), compile = False)
        columns[variant] = np.argmax(model.predict(images, batch_size = 32, verbose = 0), axis = 1)

        # Cross-check against the Grad-CAM forward pass, which used the same clean images
        per_image = pd.read_csv(os.path.join(SUMMARY_DIR, f"{variant}_per_image.csv"))
        per_image = per_image[per_image["split"] == "validation"].reset_index(drop = True)
        if not (per_image["file_name"] == image_table["file_name"]).all():
            raise ValueError(f"{variant}: validation image order differs from {variant}_per_image.csv")
        mismatches = int((per_image["pred_index"].to_numpy() != columns[variant]).sum())
        if mismatches:
            raise ValueError(f"{variant}: {mismatches} clean predictions differ from the Grad-CAM forward pass")
        print(f"{variant}: predicted {len(images)} clean images; matches Grad-CAM forward pass")
    true_indices = image_table["true_index"].to_numpy()
    return pd.DataFrame(columns), true_indices, image_table


def freshness_scores(true_indices, predictions, is_rotten):
    true_rotten, predicted_rotten = is_rotten[true_indices], is_rotten[predictions]
    return {"freshness_accuracy": (true_rotten == predicted_rotten).mean(),
            "fresh_recall": (~predicted_rotten[~true_rotten]).mean(),
            "rotten_recall": predicted_rotten[true_rotten].mean()}


def plot_full_matrices(true_indices, predictions, class_count):
    figure, axes = plt.subplots(2, 3, figsize = (15, 10))
    for axis, variant in zip(axes.ravel(), VARIANTS):
        matrix = confusion_matrix(true_indices, predictions[variant].to_numpy(), labels = range(class_count))
        display = ConfusionMatrixDisplay(confusion_matrix = matrix, display_labels = SHORT_NAMES)
        display.plot(cmap = COLOR_MAP, ax = axis, colorbar = False, text_kw = {"fontsize": 8})
        threshold = (matrix.max() + matrix.min()) / 2
        for text, value in zip(display.text_.ravel(), matrix.ravel()):
            text.set_color(TEXT_ON_DARK_CELLS if value > threshold else TEXT_ON_LIGHT_CELLS)
        plt.setp(axis.get_xticklabels(), rotation = 90, ha = "center")
        axis.set_title(variant)
    figure.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "confusion_matrices_clean.png")
    figure.savefig(save_path, dpi = DPI)
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok = True)
    class_names = get_class_names()
    clean, true_indices, image_table = predict_clean(class_names)
    clean.to_csv(CLEAN_PREDS_PATH)

    augmented = pd.read_csv(Y_PREDS_PATH, index_col = 0)
    if len(augmented) != len(clean):
        raise ValueError(f"y_preds.csv has {len(augmented)} rows, clean predictions have {len(clean)}")

    is_rotten = np.array([name.startswith("Rotten") for name in class_names])
    fruit_of_class = np.array([name.replace("Fresh", "").replace("Rotten", "") for name in class_names])
    image_fruit = fruit_of_class[true_indices]

    variant_rows, fruit_rows, class_rows = [], [], []
    for source, table in (("augmented", augmented), ("clean", clean)):
        for variant in VARIANTS:
            predictions = table[variant].to_numpy()
            correct = predictions == true_indices
            variant_rows.append({"source": source, "variant": variant, "accuracy": correct.mean(),
                                 "correct": int(correct.sum()), **freshness_scores(true_indices, predictions, is_rotten)})
            for fruit in sorted(set(fruit_of_class)):
                mask = image_fruit == fruit
                fruit_rows.append({"source": source, "variant": variant, "fruit": fruit,
                                   "correct_of_20": int(correct[mask].sum()),
                                   **freshness_scores(true_indices[mask], predictions[mask], is_rotten)})
            for class_index, class_name in enumerate(class_names):
                mask = true_indices == class_index
                class_rows.append({"source": source, "variant": variant, "class_name": class_name,
                                   "correct_of_10": int(correct[mask].sum())})

    pd.DataFrame(variant_rows).to_csv(os.path.join(OUTPUT_DIR, "accuracy_by_variant.csv"), index = False)
    pd.DataFrame(fruit_rows).to_csv(os.path.join(OUTPUT_DIR, "accuracy_by_fruit.csv"), index = False)
    pd.DataFrame(class_rows).to_csv(os.path.join(OUTPUT_DIR, "class_correct.csv"), index = False)
    plot_full_matrices(true_indices, clean, len(class_names))
    print(f"Saved tables to {os.path.relpath(OUTPUT_DIR, REPO_DIR)}")


if __name__ == "__main__":
    main()
