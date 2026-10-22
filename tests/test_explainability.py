"""
Unit tests for Grad-CAM explainability and neural saliency engine.
"""

import pytest
import numpy as np
import tensorflow as tf

from tensoredge.core.model import TensorEdgeAnomalyNet
from tensoredge.utils.explainability import GradCAMExplainer


def test_gradcam_computation_shapes_and_bounds():
    model = TensorEdgeAnomalyNet(base_filters=16, latent_dim=32, projection_dim=16)
    inputs = tf.random.uniform((2, 64, 64, 3), minval=0.0, maxval=1.0)
    
    # Warm up model graph
    _ = model(inputs, training=False)

    explainer = GradCAMExplainer(model, target_stage="bottleneck")
    cam = explainer.compute_gradcam(inputs)

    assert cam.shape == (2, 64, 64, 1)
    assert not tf.reduce_any(tf.math.is_nan(cam))
    assert tf.reduce_all(cam >= 0.0)
    assert tf.reduce_all(cam <= 1.0)


def test_gradcam_explain_report_keys():
    model = TensorEdgeAnomalyNet(base_filters=16, latent_dim=32, projection_dim=16)
    sample_image = np.random.uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)
    _ = model(tf.expand_dims(sample_image, axis=0), training=False)

    explainer = GradCAMExplainer(model)
    report = explainer.explain(sample_image, threshold=0.35)

    assert "anomaly_score" in report
    assert "is_anomalous" in report
    assert "reconstruction_heatmap" in report
    assert "gradcam_heatmap" in report
    assert "composite_saliency" in report
    assert "reconstruction_overlay" in report
    assert "gradcam_overlay" in report

    assert report["reconstruction_heatmap"].shape == (64, 64)
    assert report["gradcam_heatmap"].shape == (64, 64)
    assert report["composite_saliency"].shape == (64, 64)
    assert report["reconstruction_overlay"].shape == (64, 64, 3)
