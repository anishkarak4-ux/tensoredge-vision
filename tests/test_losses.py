"""
Unit tests for custom loss functions.
"""

import pytest
import numpy as np
import tensorflow as tf

from tensoredge.core.losses import (
    StructuralSimilarityLoss,
    FocalAnomalyLoss,
    MultiTaskCompositeLoss,
)


def test_ssim_loss_identical_and_degraded():
    loss_fn = StructuralSimilarityLoss(filter_size=7)
    x = tf.random.uniform((2, 32, 32, 3), minval=0.0, maxval=1.0)

    # Identical images should have near zero SSIM loss
    loss_ident = loss_fn(x, x).numpy()
    assert loss_ident < 1e-4

    # Degraded image should have significantly higher loss
    degraded = tf.clip_by_value(x + tf.random.normal(x.shape, stddev=0.3), 0.0, 1.0)
    loss_deg = loss_fn(x, degraded).numpy()
    assert loss_deg > loss_ident


def test_focal_loss_numerical_stability():
    loss_fn = FocalAnomalyLoss(alpha=0.75, gamma=2.0)
    y_true = tf.constant([[1.0], [0.0], [1.0], [0.0]])
    y_pred = tf.constant([[0.999], [0.001], [0.5], [0.5]])

    loss = loss_fn(y_true, y_pred)
    assert not tf.math.is_nan(loss)
    assert loss.numpy() > 0.0


def test_multitask_composite_loss_components():
    loss_fn = MultiTaskCompositeLoss(w_ssim=0.5, w_l1=0.3, w_focal=0.2, w_latent=0.1)

    targets = {
        "image": tf.random.uniform((2, 32, 32, 3), 0.0, 1.0),
        "label": tf.constant([[1.0], [0.0]]),
    }
    predictions = {
        "reconstruction": tf.random.uniform((2, 32, 32, 3), 0.0, 1.0),
        "anomaly_score": tf.constant([[0.8], [0.2]]),
        "projection": tf.math.l2_normalize(tf.random.normal((2, 16)), axis=-1),
    }

    losses_dict = loss_fn.compute_loss_dict(targets, predictions)
    assert "total_loss" in losses_dict
    assert "loss_ssim" in losses_dict
    assert "loss_l1" in losses_dict
    assert "loss_focal" in losses_dict
    assert "loss_latent" in losses_dict
    assert not tf.math.is_nan(losses_dict["total_loss"])

    # Test direct callable returns scalar
    scalar_loss = loss_fn(targets, predictions)
    assert not tf.math.is_nan(scalar_loss)
    assert scalar_loss.numpy() > 0.0
