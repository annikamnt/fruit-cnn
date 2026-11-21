"""Reflection slide: correct fresh predictions with evidence on the fruit next to correct rotten predictions with evidence
on the background, for strawberry and banana; jujube, small in every photo, has background evidence for both classes
(Original model, clean test images).

Image titles give the true and predicted class with its probability. Saves Figures_clean/Original_fresh_vs_rotten_background_gradcam.png.
"""
import os

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gradcam import HEATMAP_DIR, MODEL_DIR, REPO_DIR, upsample_cam
from plot_examples import CLEAN_OUTPUT_DIR, OVERLAY_ALPHA, explained_cam, load_image, readable

VARIANT = "Original"
# Clearest correct cases by the internal on-fruit check (highest for fresh, lowest for rotten), then checked by eye
EXAMPLES = [
    ("FreshStrawberry (160).jpg", "RottenStrawberry (153).jpg"),
    ("FreshBanana (105).jpg", "RottenBanana (110).jpg"),
    # Every correct Original jujube map rings the fruit (border share 0.51-0.65); these two checked by eye
    ("FreshJujube (16).jpg", "RottenJujube (23).jpg"),
]
FIGURE_NAME = f"{VARIANT}_fresh_vs_rotten_background_gradcam"


def main():
    data = np.load(os.path.join(HEATMAP_DIR, f"{VARIANT}_gradcam.npz"))
    model = keras.models.load_model(os.path.join(MODEL_DIR, f"cnn_{VARIANT}.keras"), compile = False)
    class_names, file_names = list(data["class_names"]), list(data["file_name"])
    start, jump = float(data["receptive_field_start"]), float(data["receptive_field_jump"])

    figure, axes = plt.subplots(len(EXAMPLES), 4, figsize = (4.3 * 4, 4.6 * len(EXAMPLES)), layout = "constrained")
    for figure_row, pair in enumerate(EXAMPLES):
        for pair_position, file_name in enumerate(pair):
            row = file_names.index(file_name)
            if str(data["split"][row]) != "validation":
                raise ValueError(f"{file_name} is a {data['split'][row]} image; expected a validation image")
            true_index, pred_index = int(data["true_index"][row]), int(data["pred_index"][row])
            if true_index != pred_index:
                raise ValueError(f"{file_name}: expected a correct prediction, got {class_names[pred_index]}")
            class_name = class_names[true_index]
            probability = float(data["probabilities"][row][true_index])

            image = load_image(class_name, file_name, VARIANT)
            heat = upsample_cam(explained_cam(model, data, row, image, true_index), start, jump)

            image_axis, cam_axis = axes[figure_row, 2 * pair_position], axes[figure_row, 2 * pair_position + 1]
            image_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
            image_axis.set_title(f"True class: {readable(class_name)}\nPredicted: {readable(class_name)} "
                                 f"(p = {probability:.3f})", fontsize = 11)
            cam_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
            overlay = cam_axis.imshow(heat / heat.max(), cmap = "jet", alpha = OVERLAY_ALPHA, vmin = 0, vmax = 1,
                                      interpolation = "bilinear")
            cam_axis.set_title(f"Grad-CAM for {readable(class_name)}", fontsize = 11)
            for axis in (image_axis, cam_axis):
                axis.axis("off")

    figure.colorbar(overlay, ax = axes, shrink = 0.6, label = "Relative Grad-CAM importance")
    save_path = os.path.join(CLEAN_OUTPUT_DIR, f"{FIGURE_NAME}.png")
    figure.savefig(save_path, dpi = 300, bbox_inches = "tight")
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


if __name__ == "__main__":
    main()
