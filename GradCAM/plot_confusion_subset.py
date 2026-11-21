"""Re-plot the study's confusion matrices in a pastel version of matplotlib's summer_r color map.

Uses the study's saved predictions (Results/y_preds.csv), so the counts are the reported results.
1. Original model, restricted to selected class subsets (other rows/columns dropped), like the *_dropped.png figures in Results/.
2. Fresh vs. rotten for all six variants, collapsing the 16 classes by freshness, like Results/All_Fresh_Rotten_dropped.png.
"""
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from gradcam import REPO_DIR, VARIANTS, Y_PREDS_PATH, get_class_names, list_images

# Prediction source: "augmented" (Results/y_preds.csv, the reported run) or "clean" (CleanEvaluation/y_preds_clean.csv)
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "augmented"
PREDICTION_PATHS = {"augmented": Y_PREDS_PATH,
                    "clean": os.path.join(REPO_DIR, "GradCAM", "CleanEvaluation", "y_preds_clean.csv")}
OUTPUT_DIR = os.path.join(REPO_DIR, "GradCAM", f"ConfusionMatrices_{SOURCE}")
SUBSET_VARIANT = "Original"
# (variant, classes) for single-matrix figures
CLASS_SUBSETS = [
    ("Original", ["FreshApple", "FreshPomegranate", "RottenApple", "RottenPomegranate"]),
    ("Grayscale", ["FreshGrape", "RottenGrape"]),
    ("Blue", ["FreshBanana", "RottenBanana"]),
]
# Subsets drawn as separate panels stacked in one column of a single figure
STACKED_SUBSETS = [
    ["FreshBanana", "RottenBanana"],
    ["FreshGrape", "RottenGrape"],
]
# (variant, focus classes): each focus class, then the remaining classes pooled by freshness ("Other Rotten", "Fresh", ...),
# like Results/Swap__Fresh_Other_Rotten_Rotten_Pomegranate_dropped.png
GROUPED_SUBSETS = [
    ("Swap", ["RottenPomegranate"]),
    ("Swap", ["FreshStrawberry", "RottenStrawberry"]),
    ("Green", ["FreshOrange", "RottenOrange", "FreshGuava", "RottenGuava"]),
    ("Red", ["FreshApple", "FreshOrange", "FreshJujube", "RottenPomegranate"]),
    # Original slide: confusion among the red fruits
    ("Original", ["FreshApple", "FreshPomegranate", "FreshStrawberry", "RottenApple", "RottenPomegranate", "RottenStrawberry"]),
]
# Clean-evaluation slides (ConfusionMatrices_clean/): only the matrices currently used; add entries as slides are updated
CLEAN_CLASS_SUBSETS = [
    ("Original", ["FreshGrape", "RottenGrape"]),
    ("Grayscale", ["FreshGrape", "RottenGrape"]),
    ("Swap", ["FreshGrape", "RottenGrape"]),
    ("Blue", ["FreshBanana", "RottenBanana"]),
]
CLEAN_GROUPED_SUBSETS = [
    ("Blue", ["FreshJujube", "FreshStrawberry", "RottenJujube", "RottenStrawberry"]),
    ("Red", ["FreshApple", "FreshOrange", "FreshJujube", "RottenPomegranate"]),
    ("Green", ["FreshOrange", "RottenOrange", "FreshGuava", "RottenGuava"]),
    ("Swap", ["RottenPomegranate"]),
    ("Original", ["FreshApple", "FreshPomegranate", "FreshStrawberry", "RottenApple", "RottenPomegranate", "RottenStrawberry"]),
]
# Fruit-level matrices (freshness ignored), drawn side by side with each panel's fruit accuracy
CLEAN_FRUIT_MATRICES = ["Original", "Grayscale"]
# One true class across all six models: rows are models, columns are the listed predicted classes plus "Other"
CLEAN_ACROSS_MODELS = [
    ("FreshStrawberry", ["FreshStrawberry", "RottenStrawberry"]),
]
BASE_COLOR_MAP = "summer_r"
PASTEL_WHITE_BLEND = 0.25
DPI = 600


def pastel_colormap(base_name, white_blend = PASTEL_WHITE_BLEND):
    """Blend a matplotlib color map toward white, giving a lighter pastel version with the same hues."""
    rgb = matplotlib.colormaps[base_name](np.linspace(0, 1, 256))[:, :3]
    pastel = rgb * (1 - white_blend) + white_blend
    return matplotlib.colors.ListedColormap(pastel, name = f"{base_name}_pastel")


COLOR_MAP = pastel_colormap(BASE_COLOR_MAP)
TEXT_ON_LIGHT_CELLS = matplotlib.colormaps[BASE_COLOR_MAP](1.0)
TEXT_ON_DARK_CELLS = "white"


def display_label(class_name):
    freshness = "Fresh" if class_name.startswith("Fresh") else "Rotten"
    return f"{freshness}\n{class_name[len(freshness):]}"


def plot_matrix(matrix, display_labels, axis):
    display = ConfusionMatrixDisplay(confusion_matrix = matrix, display_labels = display_labels)
    display.plot(cmap = COLOR_MAP, ax = axis, colorbar = False, text_kw = {"fontsize": 20})
    # Same midpoint rule sklearn uses to switch text color, with higher-contrast colors for the pastel map
    threshold = (matrix.max() + matrix.min()) / 2
    for text, value in zip(display.text_.ravel(), matrix.ravel()):
        text.set_color(TEXT_ON_DARK_CELLS if value > threshold else TEXT_ON_LIGHT_CELLS)


def subset_matrix(class_names, true_indices, predictions, selected_classes, variant = SUBSET_VARIANT):
    keep = [class_names.index(c) for c in selected_classes]
    return confusion_matrix(true_indices, predictions[variant].to_numpy(),
                            labels = range(len(class_names)))[np.ix_(keep, keep)]


def plot_stacked_subsets(class_names, true_indices, predictions, subsets):
    side = 1.2 + 1.2 * len(subsets[0])
    figure, axes = plt.subplots(len(subsets), 1, figsize = (side, side * 0.9 * len(subsets)))
    for axis, selected_classes in zip(np.atleast_1d(axes), subsets):
        matrix = subset_matrix(class_names, true_indices, predictions, selected_classes)
        plot_matrix(matrix, [display_label(c) for c in selected_classes], axis)
        print(f"{'/'.join(selected_classes)}: {matrix.tolist()}")
    figure.tight_layout()

    fruits = "_".join(subset[0].replace("Fresh", "") for subset in subsets)
    save_path = os.path.join(OUTPUT_DIR, f"{SUBSET_VARIANT}__{fruits}_dropped.png")
    figure.savefig(save_path, dpi = DPI)
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def plot_class_subset(class_names, true_indices, predictions, selected_classes, variant):
    matrix = subset_matrix(class_names, true_indices, predictions, selected_classes, variant)

    # Scale the figure with the number of classes so cells stay a similar size
    side = 1.2 + 1.2 * len(selected_classes)
    figure, axis = plt.subplots(figsize = (side, side * 0.9))
    plot_matrix(matrix, [display_label(c) for c in selected_classes], axis)
    figure.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, f"{variant}__{'_'.join(selected_classes)}_dropped.png")
    figure.savefig(save_path, dpi = DPI)
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}\n{matrix}")


def grouped_file_name(variant, focus_classes):
    """Short file name for a grouped matrix, kept under the Windows path limit.

    A fruit with both freshness levels in focus is named once (Apple); one with a single level keeps it (FreshApple).
    """
    fruits = list(dict.fromkeys(c.replace("Fresh", "").replace("Rotten", "") for c in focus_classes))
    parts = []
    for fruit in fruits:
        levels = [c for c in focus_classes if c.endswith(fruit) and c[:-len(fruit)] in ("Fresh", "Rotten")]
        parts.append(fruit if len(levels) == 2 else levels[0])
    return f"{variant}__{'_'.join(parts)}_grouped.png"


def plot_grouped_subset(class_names, true_indices, predictions, variant, focus_classes):
    """Collapse the 16 classes into the focus classes plus the remaining classes pooled by freshness.

    A freshness that has a focus class is labelled "Other <freshness>"; one without is labelled just "<freshness>".
    """
    focus_freshness = {"Fresh" if c.startswith("Fresh") else "Rotten" for c in focus_classes}
    pooled = [f for f in ("Fresh", "Rotten") if f in focus_freshness] + [f for f in ("Fresh", "Rotten") if f not in focus_freshness]
    labels = [display_label(c) for c in focus_classes]
    labels += [f"Other\n{f}" if f in focus_freshness else f for f in pooled]

    groups = np.array([focus_classes.index(name) if name in focus_classes
                       else len(focus_classes) + pooled.index("Fresh" if name.startswith("Fresh") else "Rotten")
                       for name in class_names])
    matrix = confusion_matrix(groups[true_indices], groups[predictions[variant].to_numpy()], labels = range(len(labels)))
    if matrix.sum() != len(true_indices):
        raise ValueError(f"{variant}: grouped matrix sums to {matrix.sum()}, expected {len(true_indices)}")

    side = 1.2 + 1.2 * len(labels)
    figure, axis = plt.subplots(figsize = (side, side * 0.9))
    plot_matrix(matrix, labels, axis)
    figure.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, grouped_file_name(variant, focus_classes))
    figure.savefig(save_path, dpi = DPI)
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}\n{matrix}")


def percent(numerator, denominator):
    """Percentage with two decimals, rounded half up from exact counts (avoids float rounding of e.g. 88.125)."""
    value = Decimal(int(numerator)) * 100 / Decimal(int(denominator))
    return f"{value.quantize(Decimal('0.01'), rounding = ROUND_HALF_UP)}%"


def plot_class_across_models(class_names, true_indices, predictions, true_class, predicted_classes):
    """Where each model's predictions for one true class go: rows are models, columns are classes plus "Other"."""
    mask = true_indices == class_names.index(true_class)
    columns = predicted_classes + ["Other"]
    matrix = np.zeros((len(VARIANTS), len(columns)), dtype = int)
    for row, variant in enumerate(VARIANTS):
        predicted = [class_names[i] for i in predictions[variant].to_numpy()[mask]]
        for name in predicted:
            matrix[row, predicted_classes.index(name) if name in predicted_classes else len(predicted_classes)] += 1
    if (matrix.sum(axis = 1) != mask.sum()).any():
        raise ValueError(f"{true_class}: rows should each sum to {mask.sum()}, got {matrix.sum(axis = 1)}")

    figure, axis = plt.subplots(figsize = (4.6, 7.2))
    axis.imshow(matrix, cmap = COLOR_MAP, vmin = 0, vmax = mask.sum())
    threshold = mask.sum() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            axis.text(column, row, str(value), ha = "center", va = "center", fontsize = 20,
                      color = TEXT_ON_DARK_CELLS if value > threshold else TEXT_ON_LIGHT_CELLS)
    axis.set_xticks(range(len(columns)), [display_label(c) if c != "Other" else c for c in columns])
    axis.set_yticks(range(len(VARIANTS)), VARIANTS)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Model")
    figure.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, f"{true_class}_across_models.png")
    figure.savefig(save_path, dpi = DPI)
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")
    print(pd.DataFrame(matrix, index = VARIANTS, columns = columns))


def plot_fruit_matrices(class_names, true_indices, predictions, variants):
    """True fruit vs predicted fruit, ignoring freshness (8 x 8), one panel per variant."""
    fruits = sorted({name.replace("Fresh", "").replace("Rotten", "") for name in class_names})
    fruit_index = np.array([fruits.index(name.replace("Fresh", "").replace("Rotten", "")) for name in class_names])

    figure, axes = plt.subplots(1, len(variants), figsize = (7.2 * len(variants), 7.0), squeeze = False)
    for axis, variant in zip(axes.ravel(), variants):
        matrix = confusion_matrix(fruit_index[true_indices], fruit_index[predictions[variant].to_numpy()],
                                  labels = range(len(fruits)))
        if matrix.sum() != len(true_indices):
            raise ValueError(f"{variant}: fruit matrix sums to {matrix.sum()}, expected {len(true_indices)}")
        plot_matrix(matrix, fruits, axis)
        plt.setp(axis.get_xticklabels(), rotation = 45, ha = "right")
        axis.set_title(f"{variant}\nFruit accuracy: {percent(np.trace(matrix), matrix.sum())}", fontsize = 12)
        print(f"{variant} fruit matrix: accuracy {percent(np.trace(matrix), matrix.sum())}\n{matrix}")
    figure.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, f"{'_vs_'.join(variants)}__fruit_only.png")
    figure.savefig(save_path, dpi = DPI)
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def plot_fresh_rotten(class_names, true_indices, predictions):
    is_rotten = np.array([name.startswith("Rotten") for name in class_names])

    figure, axes = plt.subplots(2, 3, figsize = (12, 7.4))
    for axis, variant in zip(axes.flatten(), VARIANTS):
        matrix = confusion_matrix(is_rotten[true_indices], is_rotten[predictions[variant].to_numpy()], labels = [False, True])
        if matrix.sum() != len(true_indices):
            raise ValueError(f"{variant}: fresh/rotten matrix sums to {matrix.sum()}, expected {len(true_indices)}")
        plot_matrix(matrix, ["Fresh", "Rotten"], axis)
        accuracy = percent(matrix[0, 0] + matrix[1, 1], matrix.sum())
        rotten_recall = percent(matrix[1, 1], matrix[1].sum())
        axis.set_title(f"{variant}\nAccuracy: {accuracy}, Rotten recall: {rotten_recall}", fontsize = 10)
        print(f"{variant}: {matrix.tolist()} | accuracy {accuracy}, rotten recall {rotten_recall}")
    figure.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, "All_Fresh_Rotten_dropped.png")
    figure.savefig(save_path, dpi = DPI)
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok = True)
    class_names = get_class_names()
    image_table = list_images(SUBSET_VARIANT, class_names)
    true_indices = image_table.loc[image_table["split"] == "validation", "true_index"].to_numpy()

    if SOURCE not in PREDICTION_PATHS:
        raise ValueError(f"Unknown source {SOURCE!r}; expected one of {list(PREDICTION_PATHS)}")
    if not os.path.exists(PREDICTION_PATHS[SOURCE]):
        raise FileNotFoundError(f"{PREDICTION_PATHS[SOURCE]} not found; run evaluate_clean.py first")
    predictions = pd.read_csv(PREDICTION_PATHS[SOURCE], index_col = 0)
    if len(predictions) != len(true_indices):
        raise ValueError(f"y_preds.csv has {len(predictions)} rows, expected {len(true_indices)} validation images")

    # The clean run only builds the matrices used on the updated (clean-evaluation) slides
    if SOURCE == "clean":
        class_subsets, grouped_subsets, stacked_subsets = CLEAN_CLASS_SUBSETS, CLEAN_GROUPED_SUBSETS, None
    else:
        class_subsets, grouped_subsets, stacked_subsets = CLASS_SUBSETS, GROUPED_SUBSETS, STACKED_SUBSETS

    for variant, selected_classes in class_subsets:
        plot_class_subset(class_names, true_indices, predictions, selected_classes, variant)
    for variant, focus_classes in grouped_subsets:
        plot_grouped_subset(class_names, true_indices, predictions, variant, focus_classes)
    if stacked_subsets:
        plot_stacked_subsets(class_names, true_indices, predictions, stacked_subsets)
    plot_fresh_rotten(class_names, true_indices, predictions)
    if SOURCE == "clean":
        plot_fruit_matrices(class_names, true_indices, predictions, CLEAN_FRUIT_MATRICES)
        for true_class, predicted_classes in CLEAN_ACROSS_MODELS:
            plot_class_across_models(class_names, true_indices, predictions, true_class, predicted_classes)


if __name__ == "__main__":
    main()
