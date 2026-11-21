"""Bar chart of 16-class accuracy (fruit and freshness both correct) on the clean test images, one bar per model.

Reads CleanEvaluation/y_preds_clean.csv (from evaluate_clean.py); saves CleanEvaluation/overall_accuracy_clean.png.
"""
import os
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from gradcam import REPO_DIR, VARIANTS, get_class_names, list_images

CLEAN_DIR = os.path.join(REPO_DIR, "GradCAM", "CleanEvaluation")
OUTPUT_PATH = os.path.join(CLEAN_DIR, "overall_accuracy_clean.png")
BAR_COLOR = "#80bf66"
THREE_CHANNEL_COLOR = "#008066"
THREE_CHANNEL_VARIANTS = {"Original", "Swap"}
TEXT_COLOR = "#222222"
DPI = 600


def percent(numerator, denominator):
    value = Decimal(int(numerator)) * 100 / Decimal(int(denominator))
    return f"{value.quantize(Decimal('0.01'), rounding = ROUND_HALF_UP)}%"


def main():
    class_names = get_class_names()
    image_table = list_images("Original", class_names)
    true_indices = image_table.loc[image_table["split"] == "validation", "true_index"].to_numpy()
    predictions = pd.read_csv(os.path.join(CLEAN_DIR, "y_preds_clean.csv"), index_col = 0)
    if len(predictions) != len(true_indices):
        raise ValueError(f"y_preds_clean.csv has {len(predictions)} rows, expected {len(true_indices)}")

    correct = pd.Series({variant: int((predictions[variant].to_numpy() == true_indices).sum()) for variant in VARIANTS})
    correct = correct.sort_values()
    total = len(true_indices)

    figure, axis = plt.subplots(figsize = (7.5, 4.2))
    colors = [THREE_CHANNEL_COLOR if variant in THREE_CHANNEL_VARIANTS else BAR_COLOR for variant in correct.index]
    axis.barh(correct.index, correct / total, color = colors, height = 0.6)
    legend_handles = [matplotlib.patches.Patch(color = THREE_CHANNEL_COLOR, label = "Three channels"),
                      matplotlib.patches.Patch(color = BAR_COLOR, label = "Reduced color")]
    axis.legend(handles = legend_handles, loc = "upper center", bbox_to_anchor = (0.5, -0.16), ncol = 2,
                frameon = False, fontsize = 10)
    for position, (variant, count) in enumerate(correct.items()):
        axis.text(count / total + 0.01, position, f"{percent(count, total)}  ({count}/{total})",
                  va = "center", fontsize = 11, color = TEXT_COLOR)
        print(f"{variant}: {count}/{total} = {percent(count, total)}")

    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axis.set_xlabel("Accuracy", fontsize = 11, color = TEXT_COLOR)
    axis.tick_params(axis = "y", labelsize = 12, length = 0)
    axis.grid(axis = "x", color = "#e6e6e6", linewidth = 0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(OUTPUT_PATH, dpi = DPI)
    plt.close(figure)
    print(f"Saved {os.path.relpath(OUTPUT_PATH, REPO_DIR)}")


if __name__ == "__main__":
    main()
