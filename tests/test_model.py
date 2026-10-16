"""
Unit tests for TensorEdgeAnomalyNet model architecture.
"""

import pytest
import numpy as np
import tensorflow as tf

from tensoredge.core.model import TensorEdgeAnomalyNet


def test_model_forward_pass_outputs():
    model = TensorEdgeAnomalyNet(base_filters=16, latent_dim=64, projection_dim=32)
    inputs = tf.random.uniform((2, 64, 64, 3), minval=0.0, maxval=1.0)
    outputs = model(inputs, training=False)

    assert "reconstruction" in outputs
    assert "anomaly_score" in outputs
    assert "projection" in outputs
    assert "latent" in outputs

    assert outputs["reconstruction"].shape == (2, 64, 64, 3)
    assert outputs["anomaly_score"].shape == (2, 1)
    assert outputs["projection"].shape == (2, 32)
    assert outputs["latent"].shape == (2, 64)

    # Check value bounds
    assert tf.reduce_all(outputs["reconstruction"] >= 0.0)
    assert tf.reduce_all(outputs["reconstruction"] <= 1.0)
    assert tf.reduce_all(outputs["anomaly_score"] >= 0.0)
    assert tf.reduce_all(outputs["anomaly_score"] <= 1.0)


def test_model_gradient_flow():
    model = TensorEdgeAnomalyNet(base_filters=16, latent_dim=64, projection_dim=32)
    inputs = tf.random.uniform((2, 64, 64, 3), minval=0.0, maxval=1.0)

    with tf.GradientTape() as tape:
        outputs = model(inputs, training=True)
        loss = (
            tf.reduce_mean(outputs["reconstruction"])
            + tf.reduce_mean(outputs["anomaly_score"])
            + tf.reduce_mean(outputs["projection"])
        )

    grads = tape.gradient(loss, model.trainable_variables)
    assert len(grads) == len(model.trainable_variables)
    for g in grads:
        assert g is not None
        assert not tf.reduce_any(tf.math.is_nan(g))


def test_model_anomaly_map_generation():
    model = TensorEdgeAnomalyNet(base_filters=16, latent_dim=64, projection_dim=32)
    inputs = tf.random.uniform((2, 64, 64, 3), minval=0.0, maxval=1.0)
    anomaly_maps = model.compute_anomaly_map(inputs)

    assert anomaly_maps.shape == (2, 64, 64, 1)
    assert tf.reduce_all(anomaly_maps >= 0.0)
    assert tf.reduce_all(anomaly_maps <= 1.0)
