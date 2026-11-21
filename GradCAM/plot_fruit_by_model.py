"""Phase 2 (per-fruit) heatmaps on the clean test images, models grouped into three-channel and reduced-color.

Overview: 16-class correct (of 20) for every fruit and model.
Per fruit: 16-class accuracy (of 20), fruit recall (of 20, freshness ignored), rotten recall (of 10) and fresh recall
(of 10, i.e. specificity with rotten as positive). Fruits in PRECISION_FRUITS also get fruit precision (of the images
predicted as this fruit, how many really were). Cells are colored by proportion.

Reads CleanEvaluation/y_preds_clean.csv; saves to GradCAM/FruitResults_clean/.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gradcam import REPO_DIR, get_class_names, list_images
from plot_confusion_subset import COLOR_MAP, TEXT_ON_DARK_CELLS, TEXT_ON_LIGHT_CELLS

CLEAN_DIR = os.path.join(REPO_DIR, "GradCAM", "CleanEvaluation")
OUTPUT_DIR = os.path.join(REPO_DIR, "GradCAM", "FruitResults_clean")
MODEL_ORDER = ["Original", "Swap", "Red", "Green", "Blue", "Grayscale"]
THREE_CHANNEL_COUNT = 2
PRECISION_FRUITS = {"Pomegranate"}  # the only fruit whose conclusion depends on over-prediction
FRUITS = ["Apple", "Banana", "Grape", "Guava", "Jujube", "Orange", "Pomegranate", "Strawberry"]
DPI = 600
TEXT_SWITCH = 0.75  # white text only on the darker cells; the pastel map stays light up to about here


def load():
    class_names = get_class_names()
    table = list_images("Original", class_names)
    true_indices = table.loc[table["split"] == "validation", "true_index"].to_numpy()
    predictions = pd.read_csv(os.path.join(CLEAN_DIR, "y_preds_clean.csv"), index_col = 0)
    if len(predictions) != len(true_indices):
        raise ValueError(f"y_preds_clean.csv has {len(predictions)} rows, expected {len(true_indices)}")
    fruit_of_class = np.array([name.replace("Fresh", "").replace("Rotten", "") for name in class_names])
    is_rotten = np.array([name.startswith("Rotten") for name in class_names])
    return true_indices, predictions, fruit_of_class, is_rotten


def fruit_scores(fruit, true_indices, predicted, fruit_of_class, is_rotten):
    true_fruit, predicted_fruit = fruit_of_class[true_indices], fruit_of_class[predicted]
    is_fruit = true_fruit == fruit
    called_fruit = predicted_fruit == fruit
    rotten_images = is_fruit & is_rotten[true_indices]
    fresh_images = is_fruit & ~is_rotten[true_indices]
    return {"correct": int((predicted[is_fruit] == true_indices[is_fruit]).sum()),
            "fruit_recall": int(called_fruit[is_fruit].sum()),
            "rotten_recall": int(is_rotten[predicted[rotten_images]].sum()),
            "fresh_recall": int((~is_rotten[predicted[fresh_images]]).sum()),
            "called_fruit": int(called_fruit.sum()), "true_count": int(is_fruit.sum()),
            "rotten_count": int(rotten_images.sum()), "fresh_count": int(fresh_images.sum())}


def draw_heatmap(proportions, texts, row_labels, figsize, save_path):
    figure, axis = plt.subplots(figsize = figsize)
    axis.imshow(proportions, cmap = COLOR_MAP, vmin = 0, vmax = 1, aspect = "auto")
    for row in range(proportions.shape[0]):
        for column in range(proportions.shape[1]):
            axis.text(column, row, texts[row][column], ha = "center", va = "center", fontsize = 16,
                      color = TEXT_ON_DARK_CELLS if proportions[row, column] > TEXT_SWITCH else TEXT_ON_LIGHT_CELLS)
    axis.axvline(THREE_CHANNEL_COUNT - 0.5, color = "white", linewidth = 6)
    axis.set_xticks(range(len(MODEL_ORDER)), MODEL_ORDER, fontsize = 11)
    axis.set_yticks(range(len(row_labels)), row_labels, fontsize = 11)
    axis.xaxis.tick_top()
    axis.tick_params(length = 0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    # Group labels above the model names
    for center, label in (((THREE_CHANNEL_COUNT - 1) / 2, "Three channels"),
                          ((THREE_CHANNEL_COUNT + len(MODEL_ORDER) - 1) / 2, "Reduced color")):
        axis.annotate(label, xy = (center, 1), xycoords = ("data", "axes fraction"), xytext = (0, 22),
                      textcoords = "offset points", ha = "center", va = "bottom", fontsize = 11, fontweight = "bold",
                      color = "#222222")
    figure.tight_layout()
    figure.savefig(save_path, dpi = DPI)
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok = True)
    true_indices, predictions, fruit_of_class, is_rotten = load()
    scores = {(fruit, model): fruit_scores(fruit, true_indices, predictions[model].to_numpy(), fruit_of_class, is_rotten)
              for fruit in FRUITS for model in MODEL_ORDER}
    if any((s["true_count"], s["rotten_count"], s["fresh_count"]) != (20, 10, 10) for s in scores.values()):
        raise ValueError("Expected 20 test images per fruit (10 fresh, 10 rotten)")

    # Overview
    correct = np.array([[scores[(fruit, model)]["correct"] for model in MODEL_ORDER] for fruit in FRUITS])
    draw_heatmap(correct / 20, correct.astype(str).tolist(), FRUITS, (7.2, 7.4),
                 os.path.join(OUTPUT_DIR, "fruit_by_model_overview.png"))
    print(pd.DataFrame(correct, index = FRUITS, columns = MODEL_ORDER), "\nWeakest fruit per model:",
          dict(zip(MODEL_ORDER, correct.min(axis = 0))))

    # One figure per fruit
    for fruit in FRUITS:
        rows = [("Accuracy\n(of 20)", "correct", 20), ("Fruit recall\n(of 20)", "fruit_recall", 20),
                ("Rotten recall\n(of 10)", "rotten_recall", 10), ("Fresh recall\n(of 10)", "fresh_recall", 10)]
        proportions, texts = [], []
        for _, key, denominator in rows:
            values = [scores[(fruit, model)][key] for model in MODEL_ORDER]
            proportions.append([v / denominator for v in values])
            texts.append([str(v) for v in values])
        labels = [label for label, _, _ in rows]
        if fruit in PRECISION_FRUITS:
            precision_texts, precision_values = [], []
            for model in MODEL_ORDER:
                s = scores[(fruit, model)]
                precision_texts.append(f"{s['fruit_recall']}/{s['called_fruit']}")
                precision_values.append(s["fruit_recall"] / s["called_fruit"] if s["called_fruit"] else 0)
            proportions.append(precision_values)
            texts.append(precision_texts)
            labels.append("Fruit precision\n(correct/predicted)")
        draw_heatmap(np.array(proportions), texts, labels, (7.6, 1.05 * len(labels) + 0.9),
                     os.path.join(OUTPUT_DIR, f"{fruit}_by_model.png"))
        print(fruit, "\n", pd.DataFrame(texts, index = [l.replace("\n", " ") for l in labels], columns = MODEL_ORDER))


if __name__ == "__main__":
    main()
