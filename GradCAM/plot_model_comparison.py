"""Phase 2 per-fruit slides: true-class Grad-CAM of every model on the same test images (clean), three-channel models
first.

Each map is overlaid on the colour photo (the same base for every model, for readability); titles give the model's
prediction and its probability, in red when wrong. Saves one figure per entry of FIGURES to Figures_clean/.
"""
import os

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gradcam import HEATMAP_DIR, MODEL_DIR, REPO_DIR, upsample_cam
from plot_examples import CLEAN_OUTPUT_DIR, OVERLAY_ALPHA, explained_cam, load_image, readable

MODEL_ORDER = ["Original", "Swap", "Grayscale", "Red", "Green", "Blue"]
THREE_CHANNEL_COUNT = 2
FIGURES = {
    # Picked for the largest gap between three-channel and reduced-color maps (internal on-fruit check), then checked by eye
    "fresh_apple_guava_by_model_gradcam": [("FreshApple", "FreshApple (100).jpg"), ("FreshGuava", "FreshGuava (12).jpg")],
    # Original, Swap, Red and Blue right and Grayscale and Green wrong on both; rotten (13) is the image of
    # Original_vs_Red_rotten_orange_gradcam
    "orange_by_model_gradcam": [("FreshOrange", "FreshOrange (12).jpg"), ("RottenOrange", "RottenOrange (13).jpg")],
    # Every model right on both, so only the evidence differs; checked by eye on the contact sheet
    "strawberry_by_model_gradcam": [("FreshStrawberry", "FreshStrawberry (1).jpg"),
                                    ("RottenStrawberry", "RottenStrawberry (152).jpg")],
    # Fresh: every model right; rotten: Swap and Grayscale wrong (both 2/10 on rotten grape), the rest right
    "grape_by_model_gradcam": [("FreshGrape", "FreshGrape (160).jpg"), ("RottenGrape", "RottenGrape (150).jpg")],
    # Fresh: every model right; rotten: every model but Original right, maps mixed between rim and background
    "pomegranate_by_model_gradcam": [("FreshPomegranate", "FreshPomegranate (14).jpg"),
                                     ("RottenPomegranate", "RottenPomegranate (17).jpg")],
}
WRONG_COLOR = "#b03a2e"
TEXT_COLOR = "#222222"


def plot_figure(figure_name, examples, models):
    row_count, reduced_count = len(examples), len(MODEL_ORDER) - THREE_CHANNEL_COUNT
    figure = plt.figure(figsize = (3.2 * (1 + len(MODEL_ORDER)) + 1.2, 3.7 * row_count + 0.5), layout = "constrained")
    # The colorbar gets its own column so every image panel is the same size
    photo_figure, three_figure, reduced_figure, colorbar_figure = figure.subfigures(
        1, 4, width_ratios = [1, THREE_CHANNEL_COUNT, reduced_count, 0.35], wspace = 0.03)
    photo_axes = photo_figure.subplots(row_count, 1, squeeze = False)[:, 0]
    three_axes = three_figure.subplots(row_count, THREE_CHANNEL_COUNT, squeeze = False)
    reduced_axes = reduced_figure.subplots(row_count, reduced_count, squeeze = False)
    three_figure.suptitle("Three channels", fontsize = 13, fontweight = "bold")
    reduced_figure.suptitle("Reduced color", fontsize = 13, fontweight = "bold")
    photo_figure.suptitle(" ", fontsize = 13)  # keeps the photos level with the model columns
    axes = np.column_stack([photo_axes, three_axes, reduced_axes])
    for axis in axes.ravel():
        axis.axis("off")

    for column, variant in enumerate(MODEL_ORDER, start = 1):
        data, model = models[variant]
        class_names, file_names = list(data["class_names"]), list(data["file_name"])
        start, jump = float(data["receptive_field_start"]), float(data["receptive_field_jump"])
        for figure_row, (class_name, file_name) in enumerate(examples):
            row = file_names.index(file_name)
            if str(data["split"][row]) != "validation":
                raise ValueError(f"{file_name} is a {data['split'][row]} image; expected a validation image")
            true_index, pred_index = class_names.index(class_name), int(data["pred_index"][row])
            if int(data["true_index"][row]) != true_index:
                raise ValueError(f"{file_name}: stored true class is {class_names[int(data['true_index'][row])]}")
            probability = float(data["probabilities"][row][pred_index])

            image = load_image(class_name, file_name, variant)
            color_image = load_image(class_name, file_name, "Original")
            heat = upsample_cam(explained_cam(model, data, row, image, true_index), start, jump)
            if heat.max() <= 0:
                raise ValueError(f"{variant} Grad-CAM for {file_name} is all zero")

            if column == 1:
                photo_axis = axes[figure_row, 0]
                photo_axis.imshow(color_image.astype("uint8"), interpolation = "bilinear")
                photo_axis.set_title(readable(class_name), fontsize = 11, fontweight = "bold")

            cam_axis = axes[figure_row, column]
            # Same colour photo under every map: the tinted single-channel images blend into the jet colours
            cam_axis.imshow(color_image.astype("uint8"), interpolation = "bilinear")
            overlay = cam_axis.imshow(heat / heat.max(), cmap = "jet", alpha = OVERLAY_ALPHA, vmin = 0, vmax = 1,
                                      interpolation = "bilinear")
            cam_axis.set_title(f"{variant}\nPredicted: {readable(class_names[pred_index])} (p = {probability:.3f})",
                               fontsize = 9.5, color = TEXT_COLOR if pred_index == true_index else WRONG_COLOR)

    colorbar_axis = colorbar_figure.add_axes([0.15, 0.2, 0.25, 0.6])
    colorbar_figure.colorbar(overlay, cax = colorbar_axis, label = "Relative Grad-CAM importance (true class)")
    save_path = os.path.join(CLEAN_OUTPUT_DIR, f"{figure_name}.png")
    figure.savefig(save_path, dpi = 300, bbox_inches = "tight")
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def main():
    models = {variant: (np.load(os.path.join(HEATMAP_DIR, f"{variant}_gradcam.npz")),
                        keras.models.load_model(os.path.join(MODEL_DIR, f"cnn_{variant}.keras"), compile = False))
              for variant in MODEL_ORDER}
    for figure_name, examples in FIGURES.items():
        plot_figure(figure_name, examples, models)


if __name__ == "__main__":
    main()
