"""2 x 2 figures: validation examples (top row) and their Grad-CAM (bottom row).

Grad-CAM is computed on the un-augmented images, so it is illustrative and separate from the reported results.
By default the predicted class is explained; an example can instead name another class to explain.
"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import keras

from gradcam import (HEATMAP_DIR, IMAGE_DIR, MODEL_DIR, REPO_DIR, SUMMARY_DIR, IMAGE_SIZE,
                     gradcam_for_class, upsample_cam)

OUTPUT_DIR = os.path.join(REPO_DIR, "GradCAM", "Figures")
# Figures for the clean-evaluation slides; kept apart from Figures/ until the old ones are archived
CLEAN_OUTPUT_DIR = os.path.join(REPO_DIR, "GradCAM", "Figures_clean")
VARIANT = "Original"
OVERLAY_ALPHA = 0.45

# Figure name -> (variant, [(file name, [classes to explain; None means the predicted class]), ...])
# Each explained class gets its own column; the image appears above the first of them
FIGURES = {
    # Swap slide: rotten apple, banana and guava, each correct in both runs; picked with the median fruit-heat ratio
    # among such images (check_banana_padding.py), so they are representative rather than the cleanest
    "Swap_rotten_apple_banana_guava_gradcam": ("Swap", [
        ("RottenApple (22).jpg", [None]),
        ("RottenBanana (106).jpg", [None]),
        ("RottenGuava (17).jpg", [None]),
    ]),
    # Both misclassified the same way in the original run (Results/y_preds.csv) and on clean images
    "Original_misclassified_apple_pomegranate_gradcam": ("Original", [
        ("RottenApple (22).jpg", [None]),
        ("RottenPomegranate (11).jpg", [None]),
    ]),
    # Correct pomegranate, then apple and jujube errors that match the original run. Apple (12) was chosen over the more
    # confident (14) because its heat reaches the edge of the speckled rot; (14)'s heat misses the main rot patch.
    # The original run's orange error (16) is called Rotten Pomegranate on the clean image (p = 0.733, orange 0.218)
    # and its Rotten Orange map was not convincing, so it is left out
    "Swap_rotten_pomegranate_gradcam": ("Swap", [
        ("RottenPomegranate (11).jpg", [None]),
        ("RottenPomegranate (12).jpg", [None]),
        ("RottenPomegranate (15).jpg", [None]),
    ]),
}

# Row-wise figures, same spec format: one row per image (the image, then one Grad-CAM per listed class).
# An optional third element lists image variants to display, one row each; the Grad-CAM is always computed on the
# model's own input variant and only overlaid on the others for reference
ROW_FIGURES = {
    # Grape: misclassified in both runs, with the most similar Fresh/Rotten Grape maps (correlation 0.95).
    # Banana: called Fresh Banana in the original run, and its Rotten Banana map is the most concentrated on the
    # padded bands among validation rotten bananas (see check_banana_padding.py)
    "Original_grape_banana_gradcam": ("Original", [
        ("FreshGrape (155).jpg", ["FreshGrape", "RottenGrape"]),
        ("RottenBanana (110).jpg", ["FreshBanana", "RottenBanana"]),
    ]),
    # Called Fresh Grape in both runs (p = 0.900); visible purple-brown discoloration that the grayscale input removes
    "Grayscale_rotten_grape_gradcam": ("Grayscale", [
        ("RottenGrape (111).jpg", ["FreshGrape", "RottenGrape"], ["Original", "Grayscale"]),
    ]),
    # Red slide: fresh apple called Fresh Orange (100, p = 0.992) and rotten pomegranate called Fresh Jujube (16, p = 0.980),
    # the most confident of each, both matching the original run; predicted-class map next to the true-class map.
    # Guava was dropped from the slide: its errors are not red-specific (fresh guavas drop in every single-channel model;
    # validation rotten guavas differ from training ones)
    "Red_apple_pomegranate_true_vs_predicted_gradcam": ("Red", [
        ("FreshApple (100).jpg", ["FreshOrange", "FreshApple"]),
        ("RottenPomegranate (16).jpg", ["FreshJujube", "RottenPomegranate"]),
    ]),
    # Green slide: rotten orange called Rotten Guava (15) and fresh guava called Rotten Orange (16), both matching the
    # original run (the most confident such cases); predicted-class map next to the true-class map
    "Green_orange_guava_true_vs_predicted_gradcam": ("Green", [
        ("RottenOrange (15).jpg", ["RottenGuava", "RottenOrange"]),
        ("FreshGuava (16).jpg", ["RottenOrange", "FreshGuava"]),
    ]),
    # Blue slide: rotten banana called Fresh Banana (101, p = 0.999; Rotten Banana under Original in both runs) and fresh strawberry called Fresh Grape (p = 0.632), both
    # matching the original run. Shown on the Blue input and the color photo for reference
    "Blue_banana_strawberry_gradcam": ("Blue", [
        ("RottenBanana (101).jpg", ["FreshBanana", "RottenBanana"], ["Blue", "Original"]),
        ("FreshStrawberry (164).jpg", ["FreshStrawberry", "FreshGrape"], ["Blue", "Original"]),
    ]),
}


# Model-comparison figures: one image, one row per model variant (its input, then one Grad-CAM per listed class)
COMPARISON_FIGURES = {
    # Strawberry slide: correct under Original and Grayscale in both runs. The fresh pick is the Original median;
    # the rotten pick is near the Grayscale median (every correct Original rotten map is off the fruit)
    "Original_vs_Grayscale_fresh_strawberry_gradcam": (
        "FreshStrawberry (159).jpg", ["Original", "Grayscale"], ["FreshStrawberry"]),
    "Original_vs_Grayscale_rotten_strawberry_gradcam": (
        "RottenStrawberry (100).jpg", ["Original", "Grayscale"], ["RottenStrawberry"]),
    # Grape slide: rotten grape correct under Original, Red and Blue in both runs (Red median pick)
    "Original_Red_Blue_rotten_grape_gradcam": (
        "RottenGrape (150).jpg", ["Original", "Red", "Blue"], ["RottenGrape"]),
    # Deformation slide: rotten orange under Red and rotten jujube under Blue, each correct in both runs (median picks)
    "Original_vs_Red_rotten_orange_gradcam": (
        "RottenOrange (13).jpg", ["Original", "Red"], ["RottenOrange"]),
    "Original_vs_Blue_rotten_jujube_gradcam": (
        "RottenJujube (21).jpg", ["Original", "Blue"], ["RottenJujube"]),
    # Rotten Grape in color (p = 0.997) but Fresh Grape in grayscale (p = 0.900), in both runs
    "Original_vs_Grayscale_rotten_grape_gradcam": (
        "RottenGrape (111).jpg", ["Original", "Grayscale"], ["FreshGrape", "RottenGrape"]),
    # Fresh Strawberry in color (p = 1.000) but Rotten Strawberry with swapped channels (p = 0.948), in both runs;
    # the only validation fresh strawberry the Swap model calls rotten in both
    "Original_vs_Swap_fresh_strawberry_gradcam": (
        "FreshStrawberry (164).jpg", ["Original", "Swap"], ["FreshStrawberry", "RottenStrawberry"]),
    # Blue slide: Rotten Banana under Original (p = 0.999) but Fresh Banana under Blue (p = 0.999), in both runs
    "Original_vs_Blue_rotten_banana_gradcam": (
        "RottenBanana (101).jpg", ["Original", "Blue"], ["FreshBanana", "RottenBanana"]),
    # Blue slide: Fresh Strawberry under Original (p = 1.000) but Fresh Grape under Blue (p = 0.632), in both runs
    "Original_vs_Blue_fresh_strawberry_gradcam": (
        "FreshStrawberry (164).jpg", ["Original", "Blue"], ["FreshStrawberry", "FreshGrape"]),
}


# Multi-example comparisons: one column per example, two rows per model variant (its input, then the Grad-CAM for the
# example's true class). Figure name -> ([file names], [variants])
MULTI_COMPARISON_FIGURES = {
    # Swap slide, rot-focused picks: the Swap example per fruit with the most Rotten-class heat on dark rot pixels
    # (heat on rot >= 1.6x its area share, peak on the rot). Pomegranate has no such example, so it is left out
    "Original_vs_Swap_rotten_apple_banana_guava_rot_focus_gradcam": (
        ["RottenApple (19).jpg", "RottenBanana (100).jpg", "RottenGuava (11).jpg"],
        ["Original", "Swap"]),
    # Swap slide: rotten apple, banana, guava and pomegranate, each correct under Swap in both runs. Apple (19) and
    # pomegranate (17) are wrong under Original in both runs; banana (102) and guava (19) are right under both, but
    # Original's rotten evidence sits off the fruit
    "Original_vs_Swap_rotten_apple_banana_guava_pomegranate_gradcam": (
        ["RottenApple (19).jpg", "RottenBanana (102).jpg", "RottenGuava (19).jpg", "RottenPomegranate (17).jpg"],
        ["Original", "Swap"]),
}


# Clean-evaluation figures (Original model slide), saved to Figures_clean/. Predictions are on the clean test images.
CLEAN_FIGURES = {
    # Blue slide: the two smallest-in-frame fruits confused on clean images: rotten jujube (26) called Fresh Jujube
    # (p = 0.901; correct in the original run) and rotten strawberry (10) called Rotten Jujube (p = 0.968; same in the
    # original run)
    "Blue_jujube_strawberry_gradcam": ("Blue", [
        ("RottenJujube (26).jpg", [None]),
        ("RottenStrawberry (10).jpg", [None]),
    ]),
    # Swap slide: rotten pomegranates, each predicted the same on clean images and in the original run: (11) correct,
    # (12) as Rotten Apple, (15) as Rotten Jujube (the zoomed-out one)
    "Swap_rotten_pomegranate_gradcam": ("Swap", [
        ("RottenPomegranate (11).jpg", [None]),
        ("RottenPomegranate (12).jpg", [None]),
        ("RottenPomegranate (15).jpg", [None]),
    ]),
    # Grayscale slide: wrong fruit, right freshness, the same way on clean images and in the original run
    "Grayscale_wrong_fruit_right_freshness_gradcam": ("Grayscale", [
        ("RottenApple (17).jpg", [None]),
        ("RottenGuava (17).jpg", [None]),
        ("FreshOrange (13).jpg", [None]),
    ]),
    # Rotten apples read as other red fruits, wrong on clean images and in the original run: (22) as Rotten Pomegranate
    # (p = 0.935, heat on the rot cavity) and (20) as Fresh Strawberry (p = 0.994, heat on the skin below the cavity)
    "Original_rotten_apple_as_pomegranate_strawberry_gradcam": ("Original", [
        ("RottenApple (22).jpg", [None]),
        ("RottenApple (20).jpg", [None]),
    ]),
}
# Grayscale slide: rotten grape (111) is Rotten Grape in color but Fresh Grape in grayscale, on clean images and in
# the original run; Grayscale gets only 2 of 10 rotten grapes right on clean images
CLEAN_COMPARISON_FIGURES = {
    # Blue slide: Rotten Banana under Original (p = 0.999) but Fresh Banana under Blue (p = 0.999), on clean images and
    # in the original run
    "Original_vs_Blue_rotten_banana_gradcam": (
        "RottenBanana (101).jpg", ["Original", "Blue"], ["FreshBanana", "RottenBanana"]),
    # Blue slide: Fresh Strawberry under Original (p = 1.000) but Fresh Grape under Blue (p = 0.632), on clean images
    # and in the original run
    "Original_vs_Blue_fresh_strawberry_gradcam": (
        "FreshStrawberry (164).jpg", ["Original", "Blue"], ["FreshStrawberry", "FreshGrape"]),
    # Swap slide: Fresh Strawberry in color (p = 1.000) but Rotten Strawberry with swapped channels (p = 0.948), on clean
    # images and in the original run
    "Original_vs_Swap_fresh_strawberry_gradcam": (
        "FreshStrawberry (164).jpg", ["Original", "Swap"], ["FreshStrawberry", "RottenStrawberry"]),
    "Original_vs_Grayscale_rotten_grape_gradcam": (
        "RottenGrape (111).jpg", ["Original", "Grayscale"], ["FreshGrape", "RottenGrape"]),
}
CLEAN_ROW_FIGURES = {
    # Red slide: fresh apple called Fresh Orange (100, p = 0.992) and rotten pomegranate called Fresh Jujube (16,
    # p = 0.980), on clean images and in the original run; predicted-class map next to the true-class map
    "Red_apple_pomegranate_true_vs_predicted_gradcam": ("Red", [
        ("FreshApple (100).jpg", ["FreshOrange", "FreshApple"]),
        ("RottenPomegranate (16).jpg", ["FreshJujube", "RottenPomegranate"]),
    ]),
    # Green slide: rotten orange called Rotten Guava (15, p = 0.690) and fresh guava called Rotten Orange (16,
    # p = 0.922), on clean images and in the original run
    "Green_orange_guava_true_vs_predicted_gradcam": ("Green", [
        ("RottenOrange (15).jpg", ["RottenGuava", "RottenOrange"]),
        ("FreshGuava (16).jpg", ["RottenOrange", "FreshGuava"]),
    ]),
    # Fresh grape called Rotten Grape on clean images and in the original run; replaces the grape/banana figure because
    # the rotten-banana error does not occur on clean images
    "Original_fresh_grape_gradcam": ("Original", [
        ("FreshGrape (155).jpg", ["FreshGrape", "RottenGrape"]),
    ]),
}


def readable(class_name):
    """'RottenPomegranate' -> 'Rotten Pomegranate'."""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", class_name)


def load_image(class_name, file_name, variant = VARIANT):
    path = os.path.join(IMAGE_DIR, variant, class_name, file_name)
    return keras.utils.img_to_array(keras.utils.load_img(path, target_size = IMAGE_SIZE, interpolation = "nearest"))


def explained_cam(model, data, row, image, class_index):
    """Return the stored predicted-class CAM, or compute one for another class (after checking the recomputation)."""
    pred_index = int(data["pred_index"][row])
    if class_index == pred_index:
        return data["cam_pred"][row]
    recomputed_pred = gradcam_for_class(model, image[None], np.array([pred_index]))[0]
    if not np.allclose(recomputed_pred, data["cam_pred"][row], rtol = 1e-4, atol = 1e-5):
        raise ValueError(f"Recomputed predicted-class Grad-CAM does not match the stored one for row {row}")
    return gradcam_for_class(model, image[None], np.array([class_index]))[0]


def plot_figure(figure_name, variant, examples, data, image_table, model, output_dir = OUTPUT_DIR):
    class_names = list(data["class_names"])
    file_names = list(data["file_name"])
    start, jump = float(data["receptive_field_start"]), float(data["receptive_field_jump"])

    column_count = sum(len(explain_classes) for _, explain_classes in examples)
    figure, axes = plt.subplots(2, column_count, figsize = (4.3 * column_count, 8.6), layout = "constrained", squeeze = False)
    for axis in axes.ravel():
        axis.axis("off")

    column = 0
    for file_name, explain_classes in examples:
        if file_name not in file_names:
            raise ValueError(f"{file_name} not found in {variant}_gradcam.npz")
        row = file_names.index(file_name)
        if str(data["split"][row]) != "validation":
            raise ValueError(f"{file_name} is a {data['split'][row]} image; expected a validation image")

        class_name = str(data["class_name"][row])
        true_index, pred_index = int(data["true_index"][row]), int(data["pred_index"][row])
        probabilities = data["probabilities"][row]
        image = load_image(class_name, file_name, variant)

        image_axis = axes[0, column]
        image_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
        image_axis.set_title(f"Model: {variant}\n"
                             f"True class: {readable(class_names[true_index])} (p = {probabilities[true_index]:.3f})\n"
                             f"Predicted class: {readable(class_names[pred_index])} (p = {probabilities[pred_index]:.3f})",
                             fontsize = 10)

        for explain_class in explain_classes:
            explain_index = pred_index if explain_class is None else class_names.index(explain_class)
            heat = upsample_cam(explained_cam(model, data, row, image, explain_index), start, jump)
            if heat.max() <= 0:
                raise ValueError(f"Grad-CAM for {file_name} ({class_names[explain_index]}) is all zero; pick another example")
            heat = heat / heat.max()

            # A lone predicted-class map keeps the short label; otherwise name the class so side-by-side maps are distinguishable
            if len(explain_classes) == 1 and explain_index == pred_index:
                cam_title = "Grad-CAM for predicted class"
            else:
                original_prediction = image_table.loc[image_table["file_name"] == file_name, "original_pred_class"].iloc[0]
                note = ("\n(predicted class in original run)"
                        if original_prediction == class_names[explain_index] and explain_index != pred_index else "")
                cam_title = (f"Grad-CAM for {readable(class_names[explain_index])} "
                             f"(p = {probabilities[explain_index]:.3f}){note}")

            cam_axis = axes[1, column]
            cam_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
            overlay = cam_axis.imshow(heat, cmap = "jet", alpha = OVERLAY_ALPHA, vmin = 0, vmax = 1, interpolation = "bilinear")
            cam_axis.set_title(cam_title, fontsize = 10)
            column += 1

    # Attach the colorbar to all axes so every panel shrinks equally; anchor it beside the Grad-CAM row
    figure.colorbar(overlay, ax = axes, shrink = 0.45, anchor = (0.0, 0.0), label = "Relative Grad-CAM importance")
    save_path = os.path.join(output_dir, f"{figure_name}.png")
    figure.savefig(save_path, dpi = 300, bbox_inches = "tight")
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def plot_row_figure(figure_name, variant, examples, data, model, output_dir = OUTPUT_DIR):
    class_names = list(data["class_names"])
    file_names = list(data["file_name"])
    start, jump = float(data["receptive_field_start"]), float(data["receptive_field_jump"])

    examples = [(example[0], example[1], example[2] if len(example) > 2 else [variant]) for example in examples]
    column_count = 1 + max(len(explain_classes) for _, explain_classes, _ in examples)
    row_count = sum(len(display_variants) for _, _, display_variants in examples)
    figure, axes = plt.subplots(row_count, column_count, figsize = (4.3 * column_count, 4.6 * row_count),
                                layout = "constrained", squeeze = False)
    for axis in axes.ravel():
        axis.axis("off")

    figure_row = 0
    for file_name, explain_classes, display_variants in examples:
        if file_name not in file_names:
            raise ValueError(f"{file_name} not found in {variant}_gradcam.npz")
        row = file_names.index(file_name)
        if str(data["split"][row]) != "validation":
            raise ValueError(f"{file_name} is a {data['split'][row]} image; expected a validation image")

        class_name = str(data["class_name"][row])
        true_index, pred_index = int(data["true_index"][row]), int(data["pred_index"][row])
        probabilities = data["probabilities"][row]
        model_input = load_image(class_name, file_name, variant)

        heats = []
        for explain_class in explain_classes:
            heat = upsample_cam(explained_cam(model, data, row, model_input, class_names.index(explain_class)), start, jump)
            if heat.max() <= 0:
                raise ValueError(f"Grad-CAM for {file_name} ({explain_class}) is all zero; pick another example")
            heats.append(heat / heat.max())

        for display_position, display_variant in enumerate(display_variants):
            image = load_image(class_name, file_name, display_variant)
            image_axis = axes[figure_row, 0]
            image_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
            if display_position == 0:
                image_axis.set_title(f"Model: {variant}\n"
                                     f"True class: {readable(class_names[true_index])} (p = {probabilities[true_index]:.3f})\n"
                                     f"Predicted class: {readable(class_names[pred_index])} (p = {probabilities[pred_index]:.3f})",
                                     fontsize = 10)
            if len(display_variants) > 1:
                row_label = "Color" if display_variant == "Original" else display_variant
                if display_variant == variant:
                    row_label += " (model input)"
                image_axis.text(-0.04, 0.5, row_label, transform = image_axis.transAxes, rotation = 90,
                                ha = "right", va = "center", fontsize = 11)

            for column, (explain_class, heat) in enumerate(zip(explain_classes, heats), start = 1):
                cam_axis = axes[figure_row, column]
                cam_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
                overlay = cam_axis.imshow(heat, cmap = "jet", alpha = OVERLAY_ALPHA, vmin = 0, vmax = 1,
                                          interpolation = "bilinear")
                if display_position == 0:
                    explain_index = class_names.index(explain_class)
                    cam_axis.set_title(f"Grad-CAM for {readable(explain_class)}\n(p = {probabilities[explain_index]:.3f})",
                                       fontsize = 10)
            figure_row += 1

    figure.colorbar(overlay, ax = axes, shrink = 0.6, label = "Relative Grad-CAM importance")
    save_path = os.path.join(output_dir, f"{figure_name}.png")
    figure.savefig(save_path, dpi = 300, bbox_inches = "tight")
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def plot_comparison_figure(figure_name, file_name, variants, explain_classes, output_dir = OUTPUT_DIR):
    column_count = 1 + len(explain_classes)
    figure, axes = plt.subplots(len(variants), column_count, figsize = (4.3 * column_count, 4.6 * len(variants)),
                                layout = "constrained", squeeze = False)
    for axis in axes.ravel():
        axis.axis("off")

    for figure_row, variant in enumerate(variants):
        data = np.load(os.path.join(HEATMAP_DIR, f"{variant}_gradcam.npz"))
        model = keras.models.load_model(os.path.join(MODEL_DIR, f"cnn_{variant}.keras"), compile = False)
        class_names = list(data["class_names"])
        file_names = list(data["file_name"])
        start, jump = float(data["receptive_field_start"]), float(data["receptive_field_jump"])
        if file_name not in file_names:
            raise ValueError(f"{file_name} not found in {variant}_gradcam.npz")
        row = file_names.index(file_name)
        if str(data["split"][row]) != "validation":
            raise ValueError(f"{file_name} is a {data['split'][row]} image; expected a validation image")

        class_name = str(data["class_name"][row])
        true_index, pred_index = int(data["true_index"][row]), int(data["pred_index"][row])
        probabilities = data["probabilities"][row]
        image = load_image(class_name, file_name, variant)

        image_axis = axes[figure_row, 0]
        image_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
        image_axis.set_title(f"Model: {variant}\n"
                             f"True class: {readable(class_names[true_index])} (p = {probabilities[true_index]:.3f})\n"
                             f"Predicted class: {readable(class_names[pred_index])} (p = {probabilities[pred_index]:.3f})",
                             fontsize = 10)

        for column, explain_class in enumerate(explain_classes, start = 1):
            explain_index = class_names.index(explain_class)
            heat = upsample_cam(explained_cam(model, data, row, image, explain_index), start, jump)
            if heat.max() <= 0:
                raise ValueError(f"{variant} Grad-CAM for {file_name} ({explain_class}) is all zero")
            cam_axis = axes[figure_row, column]
            cam_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
            overlay = cam_axis.imshow(heat / heat.max(), cmap = "jet", alpha = OVERLAY_ALPHA, vmin = 0, vmax = 1,
                                      interpolation = "bilinear")
            cam_axis.set_title(f"Grad-CAM for {readable(explain_class)}\n(p = {probabilities[explain_index]:.3f})",
                               fontsize = 10)

    figure.colorbar(overlay, ax = axes, shrink = 0.6, label = "Relative Grad-CAM importance")
    save_path = os.path.join(output_dir, f"{figure_name}.png")
    figure.savefig(save_path, dpi = 300, bbox_inches = "tight")
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def plot_multi_comparison_figure(figure_name, file_names, variants):
    figure, axes = plt.subplots(2 * len(variants), len(file_names), figsize = (4.3 * len(file_names), 4.6 * 2 * len(variants)),
                                layout = "constrained", squeeze = False)
    for axis in axes.ravel():
        axis.axis("off")

    for variant_index, variant in enumerate(variants):
        data = np.load(os.path.join(HEATMAP_DIR, f"{variant}_gradcam.npz"))
        model = keras.models.load_model(os.path.join(MODEL_DIR, f"cnn_{variant}.keras"), compile = False)
        class_names, data_files = list(data["class_names"]), list(data["file_name"])
        start, jump = float(data["receptive_field_start"]), float(data["receptive_field_jump"])
        for column, file_name in enumerate(file_names):
            if file_name not in data_files:
                raise ValueError(f"{file_name} not found in {variant}_gradcam.npz")
            row = data_files.index(file_name)
            if str(data["split"][row]) != "validation":
                raise ValueError(f"{file_name} is a {data['split'][row]} image; expected a validation image")
            class_name = str(data["class_name"][row])
            true_index, pred_index = int(data["true_index"][row]), int(data["pred_index"][row])
            probabilities = data["probabilities"][row]
            image = load_image(class_name, file_name, variant)

            image_axis = axes[2 * variant_index, column]
            image_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
            image_axis.set_title(f"Model: {variant}\n"
                                 f"True class: {readable(class_names[true_index])} (p = {probabilities[true_index]:.3f})\n"
                                 f"Predicted class: {readable(class_names[pred_index])} (p = {probabilities[pred_index]:.3f})",
                                 fontsize = 10)

            heat = upsample_cam(explained_cam(model, data, row, image, true_index), start, jump)
            if heat.max() <= 0:
                raise ValueError(f"{variant} Grad-CAM for {file_name} ({class_name}) is all zero")
            cam_axis = axes[2 * variant_index + 1, column]
            cam_axis.imshow(image.astype("uint8"), interpolation = "bilinear")
            overlay = cam_axis.imshow(heat / heat.max(), cmap = "jet", alpha = OVERLAY_ALPHA, vmin = 0, vmax = 1,
                                      interpolation = "bilinear")
            cam_axis.set_title(f"Grad-CAM for {readable(class_name)}\n(p = {probabilities[true_index]:.3f})", fontsize = 10)

    figure.colorbar(overlay, ax = axes, shrink = 0.4, label = "Relative Grad-CAM importance")
    save_path = os.path.join(OUTPUT_DIR, f"{figure_name}.png")
    figure.savefig(save_path, dpi = 300, bbox_inches = "tight")
    plt.close(figure)
    print(f"Saved {os.path.relpath(save_path, REPO_DIR)}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok = True)
    for figure_name, (file_name, variants, explain_classes) in COMPARISON_FIGURES.items():
        plot_comparison_figure(figure_name, file_name, variants, explain_classes)
    os.makedirs(CLEAN_OUTPUT_DIR, exist_ok = True)
    for figure_name, (file_name, variants, explain_classes) in CLEAN_COMPARISON_FIGURES.items():
        plot_comparison_figure(figure_name, file_name, variants, explain_classes, CLEAN_OUTPUT_DIR)
    for figure_name, (file_names, variants) in MULTI_COMPARISON_FIGURES.items():
        plot_multi_comparison_figure(figure_name, file_names, variants)
    os.makedirs(CLEAN_OUTPUT_DIR, exist_ok = True)
    for figures, plotter, output_dir in ((FIGURES, "grid", OUTPUT_DIR), (ROW_FIGURES, "rows", OUTPUT_DIR),
                                         (CLEAN_FIGURES, "grid", CLEAN_OUTPUT_DIR),
                                         (CLEAN_ROW_FIGURES, "rows", CLEAN_OUTPUT_DIR)):
        for figure_name, (variant, examples) in figures.items():
            data = np.load(os.path.join(HEATMAP_DIR, f"{variant}_gradcam.npz"))
            model = keras.models.load_model(os.path.join(MODEL_DIR, f"cnn_{variant}.keras"), compile = False)
            if plotter == "grid":
                image_table = pd.read_csv(os.path.join(SUMMARY_DIR, f"{variant}_per_image.csv"))
                plot_figure(figure_name, variant, examples, data, image_table, model, output_dir)
            else:
                plot_row_figure(figure_name, variant, examples, data, model, output_dir)


if __name__ == "__main__":
    main()
