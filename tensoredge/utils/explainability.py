"""
Neural Saliency and Grad-CAM (Gradient-Weighted Class Activation Mapping) Engine.
Enables deep model interpretability by tracking gradient flow through intermediate
convolutional feature maps using tf.GradientTape.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import tensorflow as tf
import cv2

from tensoredge.core.model import TensorEdgeAnomalyNet
from tensoredge.utils.visualization import render_anomaly_overlay


class GradCAMExplainer:
    """
    Computes Gradient-weighted Class Activation Mapping (Grad-CAM)
    on subclassed TensorEdge-Vision models for explainable anomaly detection.
    """

    def __init__(self, model: TensorEdgeAnomalyNet, target_stage: str = "bottleneck"):
        self.model = model
        self.target_stage = target_stage

    @tf.function
    def compute_gradcam(self, input_tensor: tf.Tensor) -> tf.Tensor:
        """
        Computes Grad-CAM spatial activation map for the anomaly classification head.
        Input: [B, H, W, 3] in [0, 1] range.
        Returns: [B, H, W, 1] normalized saliency heatmaps in [0, 1] range.
        """
        batch_size = tf.shape(input_tensor)[0]
        h = tf.shape(input_tensor)[1]
        w = tf.shape(input_tensor)[2]

        with tf.GradientTape() as tape:
            # Forward pass through encoder stages
            e1 = self.model.enc_block1(input_tensor, training=False)
            d1 = self.model.down1(e1)

            e2 = self.model.enc_block2(d1, training=False)
            d2 = self.model.down2(e2)

            e3 = self.model.enc_block3(d2, training=False)
            d3 = self.model.down3(e3)

            # Target feature activation map
            target_features = self.model.bottleneck(d3, training=False)
            tape.watch(target_features)

            # Forward pass through classification head
            latent, _ = self.model.fusion(target_features, training=False)
            cls_feat = self.model.classifier_dense1(latent)
            anomaly_score = self.model.classifier_head(cls_feat)

        # Compute gradient of anomaly score with respect to target feature maps
        grads = tape.gradient(anomaly_score, target_features)

        # Global average pool gradients across spatial dimensions [B, H_feat, W_feat, C] -> [B, 1, 1, C]
        pooled_grads = tf.reduce_mean(grads, axis=[1, 2], keepdims=True)

        # Weight the feature channels by corresponding gradient importance
        weighted_features = target_features * pooled_grads
        cam = tf.reduce_sum(weighted_features, axis=-1, keepdims=True)

        # Apply ReLU to focus strictly on features with positive influence on anomaly score
        cam = tf.nn.relu(cam)

        # Upsample CAM to original image dimensions
        cam_resized = tf.image.resize(
            cam, [h, w], method=tf.image.ResizeMethod.BILINEAR
        )

        # Min-max normalization per sample with numerical stability epsilon
        min_val = tf.reduce_min(cam_resized, axis=[1, 2, 3], keepdims=True)
        max_val = tf.reduce_max(cam_resized, axis=[1, 2, 3], keepdims=True)
        norm_cam = (cam_resized - min_val) / (max_val - min_val + 1e-6)

        return norm_cam

    def explain(
        self, image: np.ndarray, threshold: float = 0.35
    ) -> Dict[str, Any]:
        """
        Generates dual explainability report comparing Structural Reconstruction Error
        against Neural Grad-CAM Saliency.
        """
        if len(image.shape) == 3:
            tensor_in = tf.expand_dims(tf.cast(image, tf.float32), axis=0)
        else:
            tensor_in = tf.cast(image, tf.float32)

        # Run forward pass
        outputs = self.model(tensor_in, training=False)
        score = float(outputs["anomaly_score"].numpy()[0, 0])
        recon = outputs["reconstruction"].numpy()[0]

        # 1. Structural Reconstruction Error Heatmap
        recon_heatmap = self.model.compute_anomaly_map(tensor_in).numpy()[0, :, :, 0]

        # 2. Neural Grad-CAM Activation Saliency
        gradcam_heatmap = self.compute_gradcam(tensor_in).numpy()[0, :, :, 0]

        # 3. Composite Dual Saliency (geometric consensus)
        composite_saliency = np.sqrt(recon_heatmap * gradcam_heatmap)
        min_c = np.min(composite_saliency)
        max_c = np.max(composite_saliency)
        composite_norm = (composite_saliency - min_c) / (max_c - min_c + 1e-6)

        raw_img = image if len(image.shape) == 3 else image[0]
        recon_overlay = render_anomaly_overlay(raw_img, recon_heatmap)
        gradcam_overlay = render_anomaly_overlay(raw_img, gradcam_heatmap, colormap=cv2.COLORMAP_VIRIDIS)
        composite_overlay = render_anomaly_overlay(raw_img, composite_norm)

        return {
            "anomaly_score": round(score, 4),
            "is_anomalous": bool(score >= threshold),
            "reconstruction_image": recon,
            "reconstruction_heatmap": recon_heatmap,
            "gradcam_heatmap": gradcam_heatmap,
            "composite_saliency": composite_norm,
            "reconstruction_overlay": recon_overlay,
            "gradcam_overlay": gradcam_overlay,
            "composite_overlay": composite_overlay,
        }
