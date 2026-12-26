"""
Visual Diagnostic Demo Script for TensorEdge-Vision.
Generates multi-class industrial inspection samples, computes reconstruction maps,
isolates defect bounding boxes, and exports composite visual diagnostic figures.
"""

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from tensoredge.core.model import TensorEdgeAnomalyNet
from tensoredge.data.synthetic import SyntheticDefectGenerator
from tensoredge.utils.logger import get_logger
from tensoredge.utils.visualization import (
    extract_defect_bounding_boxes,
    render_anomaly_overlay,
)

logger = get_logger("tensoredge.demo")


def main():
    logger.info("Initializing TensorEdge-Vision Diagnostic Demo...")
    img_h, img_w = 128, 128

    # Build model
    model = TensorEdgeAnomalyNet(base_filters=32, latent_dim=128, projection_dim=64)
    dummy = tf.zeros((1, img_h, img_w, 3), dtype=tf.float32)
    _ = model(dummy, training=False)
    _ = model.compute_anomaly_map(dummy)

    # Check for trained weights
    weights_path = "models/checkpoints/final_model_weights.weights.h5"
    if os.path.exists(weights_path):
        logger.info(f"Loading trained model weights from {weights_path}...")
        model.load_weights(weights_path)
    else:
        logger.warning(f"No trained weights found at {weights_path}. Running with initialized model.")

    # Generate test cases
    gen = SyntheticDefectGenerator(height=img_h, width=img_w, seed=101)
    test_cases = [
        ("Nominal Surface", *gen.generate_sample(is_anomalous=False)),
        ("Micro-Scratch Defect", *gen.inject_scratch(gen.generate_surface_texture()), 1.0, "scratch"),
        ("Micro-Crack Defect", *gen.inject_crack(gen.generate_surface_texture()), 1.0, "crack"),
        ("Pinhole Void Defect", *gen.inject_void(gen.generate_surface_texture()), 1.0, "void"),
    ]

    os.makedirs("reports", exist_ok=True)
    _, axes = plt.subplots(len(test_cases), 4, figsize=(14, 3.2 * len(test_cases)))
    plt.subplots_adjust(wspace=0.25, hspace=0.35)

    col_titles = ["Input Image", "Reconstruction", "Raw Anomaly Heatmap", "Defect Localization Overlay"]

    for row_idx, (case_title, image, mask, label, defect_type) in enumerate(test_cases):
        tensor_in = tf.expand_dims(tf.cast(image, tf.float32), axis=0)

        outputs = model(tensor_in, training=False)
        recon = outputs["reconstruction"].numpy()[0]
        score = float(outputs["anomaly_score"].numpy()[0, 0])
        heatmap = model.compute_anomaly_map(tensor_in).numpy()[0, :, :, 0]

        # Extract bounding boxes
        boxes = extract_defect_bounding_boxes(heatmap, threshold=0.35, min_area=8)

        # Render overlay
        overlay = render_anomaly_overlay(image, heatmap, alpha=0.45)

        # Draw detected bounding boxes on overlay
        for b in boxes:
            cv2.rectangle(overlay, (b["xmin"], b["ymin"]), (b["xmax"], b["ymax"]), (0, 255, 0), 2)
            cv2.putText(
                overlay, f"{b['confidence']:.2f}",
                (b["xmin"], max(b["ymin"] - 4, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1,
            )

        # Plot 4 columns
        ax_in = axes[row_idx, 0]
        ax_in.imshow(np.clip(image, 0, 1))
        ax_in.set_ylabel(f"{case_title}\nScore: {score:.3f}", fontsize=11, fontweight="bold")
        if row_idx == 0:
            ax_in.set_title(col_titles[0], fontsize=12, fontweight="bold")
        ax_in.axis("off")

        ax_rec = axes[row_idx, 1]
        ax_rec.imshow(np.clip(recon, 0, 1))
        if row_idx == 0:
            ax_rec.set_title(col_titles[1], fontsize=12, fontweight="bold")
        ax_rec.axis("off")

        ax_hm = axes[row_idx, 2]
        ax_hm.imshow(heatmap, cmap="inferno", vmin=0.0, vmax=1.0)
        if row_idx == 0:
            ax_hm.set_title(col_titles[2], fontsize=12, fontweight="bold")
        ax_hm.axis("off")

        ax_ov = axes[row_idx, 3]
        ax_ov.imshow(overlay)
        box_count = len(boxes)
        ax_ov.set_xlabel(f"{box_count} Defect ROI(s) Detected", fontsize=10)
        if row_idx == 0:
            ax_ov.set_title(col_titles[3], fontsize=12, fontweight="bold")
        ax_ov.axis("off")

    output_fig_path = "reports/demo_heatmaps.png"
    plt.savefig(output_fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Visual diagnostic demonstration figure exported successfully to {output_fig_path}")


if __name__ == "__main__":
    main()
