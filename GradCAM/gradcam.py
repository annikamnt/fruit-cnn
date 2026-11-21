"""Grad-CAM for the six color-variant fruit-freshness CNNs.

Reads Models/ and ColorVariants/ without modifying them. Writes only to GradCAM/Heatmaps and GradCAM/Summaries.
Each model is explained on its own variant's 800 un-augmented 128 x 128 images, for both the true and the predicted class.
"""
import os
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from scipy.ndimage import map_coordinates

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_DIR = os.path.join(REPO_DIR, "ColorVariants")
MODEL_DIR = os.path.join(REPO_DIR, "Models")
Y_PREDS_PATH = os.path.join(REPO_DIR, "Results", "y_preds.csv")
HEATMAP_DIR = os.path.join(REPO_DIR, "GradCAM", "Heatmaps")
SUMMARY_DIR = os.path.join(REPO_DIR, "GradCAM", "Summaries")

VARIANTS = ["Original", "Grayscale", "Swap", "Red", "Green", "Blue"]
IMAGE_SIZE = (128, 128)
IMAGES_PER_CLASS = 50
VALIDATION_SPLIT = 0.2
BATCH_SIZE = 32
BORDER_WIDTH = 16
UNIFORM_BORDER_FRACTION = 1 - ((IMAGE_SIZE[0] - 2 * BORDER_WIDTH) / IMAGE_SIZE[0]) ** 2


def get_class_names():
    """Class order used by flow_from_directory: alphabetical subfolder names."""
    variant_dir = os.path.join(IMAGE_DIR, VARIANTS[0])
    return sorted(name for name in os.listdir(variant_dir) if os.path.isdir(os.path.join(variant_dir, name)))


def list_images(variant, class_names):
    """List images in flow_from_directory order, tagging the train/validation split it used.

    Keras sorts file names alphabetically within each class and assigns the first 20% to validation.
    """
    records = []
    for class_index, class_name in enumerate(class_names):
        class_dir = os.path.join(IMAGE_DIR, variant, class_name)
        file_names = sorted(name for name in os.listdir(class_dir) if name.lower().endswith(".jpg"))
        if len(file_names) != IMAGES_PER_CLASS:
            raise ValueError(f"Expected {IMAGES_PER_CLASS} images in {class_dir}, found {len(file_names)}")

        validation_count = int(VALIDATION_SPLIT * len(file_names))
        for position, file_name in enumerate(file_names):
            records.append({
                "variant": variant,
                "class_name": class_name,
                "freshness": "Fresh" if class_name.startswith("Fresh") else "Rotten",
                "fruit": class_name.replace("Fresh", "").replace("Rotten", ""),
                "file_name": file_name,
                "split": "validation" if position < validation_count else "train",
                "true_index": class_index,
            })
    return pd.DataFrame(records)


def load_images(variant, image_table):
    """Load RGB images as raw 0-255 floats, matching the training pipeline (no rescaling, no augmentation)."""
    images = []
    for class_name, file_name in zip(image_table["class_name"], image_table["file_name"]):
        path = os.path.join(IMAGE_DIR, variant, class_name, file_name)
        image = keras.utils.load_img(path, color_mode = "rgb", target_size = IMAGE_SIZE, interpolation = "nearest")
        images.append(keras.utils.img_to_array(image))
    return np.stack(images).astype("float32")


def split_model(model):
    """Split the Sequential model into (layers up to the last conv, layers after it, final Dense)."""
    layers = [layer for layer in model.layers if not isinstance(layer, keras.layers.InputLayer)]
    conv_positions = [i for i, layer in enumerate(layers) if isinstance(layer, keras.layers.Conv2D)]
    last_conv_position = conv_positions[-1]

    output_layer = layers[-1]
    if not isinstance(output_layer, keras.layers.Dense) or output_layer.activation.__name__ != "softmax":
        raise ValueError(f"Expected a softmax Dense output layer, got {output_layer.__class__.__name__} "
                         f"with activation {getattr(output_layer, 'activation', None)}")

    return layers[:last_conv_position + 1], layers[last_conv_position + 1:-1], output_layer


def receptive_field_geometry(feature_layers):
    """Return (start, jump, size): input-pixel center of feature cell 0, pixel step between cells, receptive field width.

    Uses standard receptive-field arithmetic; only valid-padding, undilated conv/pool layers are supported.
    """
    start, jump, size = 0.0, 1.0, 1.0
    for layer in feature_layers:
        if isinstance(layer, keras.layers.Conv2D):
            kernel, stride = layer.kernel_size[0], layer.strides[0]
            if layer.dilation_rate[0] != 1:
                raise ValueError(f"Dilated convolution in {layer.name} is not supported")
        elif isinstance(layer, keras.layers.MaxPooling2D):
            kernel, stride = layer.pool_size[0], layer.strides[0]
        else:
            raise ValueError(f"Unexpected layer {layer.name} ({layer.__class__.__name__}) before the last conv layer")
        if layer.padding != "valid":
            raise ValueError(f"Layer {layer.name} uses padding '{layer.padding}'; only 'valid' is supported")

        start += (kernel - 1) / 2 * jump
        size += (kernel - 1) * jump
        jump *= stride
    return start, jump, size


def run_layers(layers, inputs):
    outputs = inputs
    for layer in layers:
        outputs = layer(outputs, training = False)
    return outputs


def compute_batch(feature_layers, head_layers, output_layer, images, true_indices):
    """Return logits, feature maps, and Grad-CAM maps (true class and predicted class) for one batch."""
    feature_maps = run_layers(feature_layers, tf.convert_to_tensor(images))
    num_classes = output_layer.units

    with tf.GradientTape(persistent = True) as tape:
        tape.watch(feature_maps)
        hidden = run_layers(head_layers, feature_maps)
        # Pre-softmax scores, so gradients don't saturate for confident predictions
        logits = tf.matmul(hidden, output_layer.kernel) + output_layer.bias
        predicted_indices = tf.argmax(logits, axis = 1)
        score_true = tf.reduce_sum(logits * tf.one_hot(true_indices, num_classes))
        score_pred = tf.reduce_sum(logits * tf.one_hot(predicted_indices, num_classes))

    # Summed scores give per-image gradients because images in a batch don't interact at inference
    cams = []
    for score in (score_true, score_pred):
        gradients = tape.gradient(score, feature_maps)
        channel_weights = tf.reduce_mean(gradients, axis = (1, 2))
        cams.append(tf.nn.relu(tf.einsum("bijk,bk->bij", feature_maps, channel_weights)).numpy())
    del tape

    return logits.numpy(), predicted_indices.numpy(), cams[0], cams[1]


def gradcam_for_class(model, images, class_indices):
    """Grad-CAM maps explaining any chosen class per image, not only the true or predicted one."""
    feature_layers, head_layers, output_layer = split_model(model)
    feature_maps = run_layers(feature_layers, tf.convert_to_tensor(images))
    with tf.GradientTape() as tape:
        tape.watch(feature_maps)
        logits = tf.matmul(run_layers(head_layers, feature_maps), output_layer.kernel) + output_layer.bias
        score = tf.reduce_sum(logits * tf.one_hot(class_indices, output_layer.units))
    gradients = tape.gradient(score, feature_maps)
    channel_weights = tf.reduce_mean(gradients, axis = (1, 2))
    return tf.nn.relu(tf.einsum("bijk,bk->bij", feature_maps, channel_weights)).numpy()


def upsample_cam(cam, start, jump, output_size = IMAGE_SIZE[0]):
    """Bilinearly map a feature-grid CAM onto input pixels, placing each cell at its true receptive-field center.

    A plain resize would stretch the 12 x 12 grid to the image edges; with valid padding the cell centers actually span
    only part of the image, so the plain resize shifts heat outward.
    """
    feature_coords = (np.arange(output_size) - start) / jump
    grid_rows, grid_cols = np.meshgrid(feature_coords, feature_coords, indexing = "ij")
    return map_coordinates(cam, [grid_rows, grid_cols], order = 1, mode = "nearest")


def border_heat_fraction(cam, start, jump):
    """Share of total heat lying within BORDER_WIDTH pixels of the image edge; NaN when the CAM is all zero."""
    heat = upsample_cam(cam, start, jump)
    total = heat.sum()
    if total <= 0:
        return np.nan
    interior = heat[BORDER_WIDTH:-BORDER_WIDTH, BORDER_WIDTH:-BORDER_WIDTH].sum()
    return float((total - interior) / total)


def softmax(logits):
    shifted = logits - logits.max(axis = 1, keepdims = True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis = 1, keepdims = True)


def process_variant(variant, class_names, original_predictions):
    t1 = time.time()
    model = keras.models.load_model(os.path.join(MODEL_DIR, f"cnn_{variant}.keras"), compile = False)
    feature_layers, head_layers, output_layer = split_model(model)
    start, jump, field_size = receptive_field_geometry(feature_layers)

    if output_layer.units != len(class_names):
        raise ValueError(f"{variant} model outputs {output_layer.units} classes but {len(class_names)} class folders exist")

    image_table = list_images(variant, class_names)
    images = load_images(variant, image_table)
    true_indices = image_table["true_index"].to_numpy()

    logits_batches, predicted_batches, cam_true_batches, cam_pred_batches = [], [], [], []
    for batch_start in range(0, len(images), BATCH_SIZE):
        batch_slice = slice(batch_start, batch_start + BATCH_SIZE)
        logits, predicted, cam_true, cam_pred = compute_batch(
            feature_layers, head_layers, output_layer, images[batch_slice], true_indices[batch_slice])
        logits_batches.append(logits)
        predicted_batches.append(predicted)
        cam_true_batches.append(cam_true)
        cam_pred_batches.append(cam_pred)

    logits = np.concatenate(logits_batches)
    predicted_indices = np.concatenate(predicted_batches)
    cam_true = np.concatenate(cam_true_batches)
    cam_pred = np.concatenate(cam_pred_batches)
    probabilities = softmax(logits)

    # The manual forward pass must reproduce the saved model's own output
    model_probabilities = np.concatenate([
        model(images[i:i + BATCH_SIZE], training = False).numpy() for i in range(0, len(images), BATCH_SIZE)])
    max_difference = np.abs(model_probabilities - probabilities).max()
    if max_difference > 1e-4:
        raise ValueError(f"{variant}: manual forward pass differs from model output by {max_difference:.2e}")

    rows = np.arange(len(images))
    image_table["true_class"] = [class_names[i] for i in true_indices]
    image_table["pred_index"] = predicted_indices
    image_table["pred_class"] = [class_names[i] for i in predicted_indices]
    image_table["correct"] = predicted_indices == true_indices
    image_table["prob_true"] = probabilities[rows, true_indices]
    image_table["prob_pred"] = probabilities[rows, predicted_indices]
    image_table["cam_true_empty"] = cam_true.max(axis = (1, 2)) <= 0
    image_table["cam_pred_empty"] = cam_pred.max(axis = (1, 2)) <= 0
    image_table["border_fraction_true"] = [border_heat_fraction(cam, start, jump) for cam in cam_true]
    image_table["border_fraction_pred"] = [border_heat_fraction(cam, start, jump) for cam in cam_pred]

    # Rows of y_preds.csv are the validation images in flow_from_directory order
    validation_mask = (image_table["split"] == "validation").to_numpy()
    original_column = original_predictions[variant].to_numpy()
    if len(original_column) != validation_mask.sum():
        raise ValueError(f"{variant}: y_preds.csv has {len(original_column)} rows, expected {validation_mask.sum()}")
    image_table["original_pred_class"] = None
    image_table.loc[validation_mask, "original_pred_class"] = [class_names[i] for i in original_column]
    agreement = np.full(len(image_table), np.nan)
    agreement[validation_mask] = (original_column == predicted_indices[validation_mask]).astype(float)
    image_table["agrees_with_original"] = agreement

    np.savez_compressed(
        os.path.join(HEATMAP_DIR, f"{variant}_gradcam.npz"),
        class_names = np.array(class_names),
        class_name = image_table["class_name"].to_numpy(dtype = str),
        file_name = image_table["file_name"].to_numpy(dtype = str),
        split = image_table["split"].to_numpy(dtype = str),
        true_index = true_indices,
        pred_index = predicted_indices,
        logits = logits,
        probabilities = probabilities,
        cam_true = cam_true,
        cam_pred = cam_pred,
        receptive_field_start = start,
        receptive_field_jump = jump,
        receptive_field_size = field_size,
    )
    image_table.to_csv(os.path.join(SUMMARY_DIR, f"{variant}_per_image.csv"), index = False)

    print(f"{variant}: done in {time.time() - t1:.1f}s\n\tfeature grid {cam_true.shape[1]}x{cam_true.shape[2]}, "
          f"cell 0 centered at pixel {start}, step {jump}px, receptive field {field_size:.0f}px\n"
          f"\tmax |manual - model| probability difference: {max_difference:.2e}")
    return image_table, original_column, true_indices[validation_mask]


def summarize_model(image_table, original_column, validation_truth):
    validation = image_table[image_table["split"] == "validation"]
    train = image_table[image_table["split"] == "train"]
    return {
        "variant": image_table["variant"].iloc[0],
        "train_accuracy_clean": train["correct"].mean(),
        "validation_accuracy_clean": validation["correct"].mean(),
        "overall_accuracy_clean": image_table["correct"].mean(),
        "validation_accuracy_original_run": (original_column == validation_truth).mean(),
        "validation_agreement_with_original_run": validation["agrees_with_original"].mean(),
        "mean_prob_pred": image_table["prob_pred"].mean(),
        "mean_prob_true": image_table["prob_true"].mean(),
        "empty_cam_true_count": int(image_table["cam_true_empty"].sum()),
        "empty_cam_pred_count": int(image_table["cam_pred_empty"].sum()),
        "mean_border_fraction_pred": image_table["border_fraction_pred"].mean(),
        "uniform_border_fraction_baseline": UNIFORM_BORDER_FRACTION,
    }


def summarize_classes(image_table):
    grouped = image_table.groupby(["variant", "class_name"], sort = False)
    summary = grouped.agg(
        accuracy_all = ("correct", "mean"),
        mean_prob_true = ("prob_true", "mean"),
        mean_border_fraction_true = ("border_fraction_true", "mean"),
        mean_border_fraction_pred = ("border_fraction_pred", "mean"),
        empty_cam_true_count = ("cam_true_empty", "sum"),
    ).reset_index()
    validation_accuracy = (image_table[image_table["split"] == "validation"]
                           .groupby(["variant", "class_name"], sort = False)["correct"].mean()
                           .rename("accuracy_validation").reset_index())
    merged = summary.merge(validation_accuracy, on = ["variant", "class_name"], how = "left", validate = "one_to_one")
    if len(merged) != len(summary):
        raise ValueError(f"Per-class merge changed row count from {len(summary)} to {len(merged)}")
    return merged


def main():
    os.makedirs(HEATMAP_DIR, exist_ok = True)
    os.makedirs(SUMMARY_DIR, exist_ok = True)

    class_names = get_class_names()
    original_predictions = pd.read_csv(Y_PREDS_PATH, index_col = 0)

    model_rows, class_tables = [], []
    for variant in VARIANTS:
        image_table, original_column, validation_truth = process_variant(variant, class_names, original_predictions)
        model_rows.append(summarize_model(image_table, original_column, validation_truth))
        class_tables.append(summarize_classes(image_table))

    model_summary = pd.DataFrame(model_rows)
    class_summary = pd.concat(class_tables, ignore_index = True)
    model_summary.to_csv(os.path.join(SUMMARY_DIR, "model_summary.csv"), index = False)
    class_summary.to_csv(os.path.join(SUMMARY_DIR, "per_class_summary.csv"), index = False)

    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print("\nModel summary:")
        print(model_summary.drop(columns = ["uniform_border_fraction_baseline"]).to_string(index = False))
        print(f"\nUniform-heat border fraction baseline ({BORDER_WIDTH}px border): {UNIFORM_BORDER_FRACTION:.4f}")


if __name__ == "__main__":
    main()
