"""
Unit tests for custom subclassed TensorFlow layers.
"""

import pytest
import numpy as np
import tensorflow as tf

from tensoredge.core.layers import (
    SpatialAttention,
    PatchEmbedding2D,
    ResidualConvBlock,
    BottleneckFusion,
)


def test_spatial_attention_forward_and_serialization():
    layer = SpatialAttention(kernel_size=7)
    x = tf.random.normal((2, 32, 32, 16))
    out = layer(x)

    assert out.shape == x.shape
    # Check layer config serialization
    config = layer.get_config()
    assert config["kernel_size"] == 7

    recreated = SpatialAttention.from_config(config)
    assert recreated.kernel_size == 7


def test_patch_embedding_forward():
    layer = PatchEmbedding2D(patch_size=4, embed_dim=32)
    x = tf.random.normal((2, 32, 32, 3))
    out = layer(x)

    # 32 / 4 = 8 spatial dimensions
    assert out.shape == (2, 8, 8, 32)


def test_residual_conv_block_shapes_and_strides():
    # Stride 1 with same filters
    block_s1 = ResidualConvBlock(filters=32, strides=1, use_attention=True)
    x1 = tf.random.normal((2, 16, 16, 32))
    out1 = block_s1(x1)
    assert out1.shape == (2, 16, 16, 32)

    # Stride 2 with channel expansion
    block_s2 = ResidualConvBlock(filters=64, strides=2, use_attention=True)
    x2 = tf.random.normal((2, 16, 16, 32))
    out2 = block_s2(x2)
    assert out2.shape == (2, 8, 8, 64)


def test_bottleneck_fusion_projection_l2_norm():
    fusion = BottleneckFusion(latent_dim=64, projection_dim=32)
    x = tf.random.normal((4, 8, 8, 128))
    latent, proj = fusion(x)

    assert latent.shape == (4, 64)
    assert proj.shape == (4, 32)

    # Verify L2 normalization of projection head
    norms = tf.norm(proj, axis=-1).numpy()
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
