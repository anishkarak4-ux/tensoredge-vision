"""
Custom Subclassed TensorFlow Keras Layers for TensorEdge-Vision.
Includes Spatial Attention, Residual Blocks, and Multi-Task Latent Fusion.
"""

from typing import Dict, Any, Optional
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="TensorEdge")
class SpatialAttention(tf.keras.layers.Layer):
    """
    Spatial Attention Module (CBAM-style spatial sub-network).
    Computes inter-spatial relationships across feature maps to highlight defect regions.
    """

    def __init__(self, kernel_size: int = 7, name: Optional[str] = None, **kwargs):
        super().__init__(name=name, **kwargs)
        if kernel_size not in (3, 7):
            raise ValueError("SpatialAttention kernel_size must be 3 or 7")
        self.kernel_size = kernel_size
        self.conv = None

    def build(self, input_shape):
        self.conv = tf.keras.layers.Conv2D(
            filters=1,
            kernel_size=self.kernel_size,
            strides=1,
            padding="same",
            activation="sigmoid",
            use_bias=False,
            name="spatial_attention_conv",
        )
        super().build(input_shape)

    def call(self, inputs, training: Optional[bool] = None):
        # inputs shape: [batch, height, width, channels]
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        concat = tf.concat([avg_pool, max_pool], axis=-1)
        scale = self.conv(concat)
        return inputs * scale

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"kernel_size": self.kernel_size})
        return config


@tf.keras.utils.register_keras_serializable(package="TensorEdge")
class PatchEmbedding2D(tf.keras.layers.Layer):
    """
    Patch Embedding Layer: projects non-overlapping 2D image patches into dense embeddings.
    """

    def __init__(
        self,
        patch_size: int = 4,
        embed_dim: int = 64,
        name: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = None
        self.norm = None

    def build(self, input_shape):
        self.proj = tf.keras.layers.Conv2D(
            filters=self.embed_dim,
            kernel_size=self.patch_size,
            strides=self.patch_size,
            padding="valid",
            name="patch_proj",
        )
        self.norm = tf.keras.layers.LayerNormalization(
            epsilon=1e-5, name="patch_norm"
        )
        super().build(input_shape)

    def call(self, inputs, training: Optional[bool] = None):
        x = self.proj(inputs)
        return self.norm(x)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
        })
        return config


@tf.keras.utils.register_keras_serializable(package="TensorEdge")
class ResidualConvBlock(tf.keras.layers.Layer):
    """
    Residual Convolutional Block with Squeeze-and-Excitation / Spatial Attention and GELU.
    Ensures stable gradient flow through deep encoder/decoder hierarchies.
    """

    def __init__(
        self,
        filters: int,
        kernel_size: int = 3,
        strides: int = 1,
        use_attention: bool = True,
        dropout_rate: float = 0.0,
        name: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.use_attention = use_attention
        self.dropout_rate = dropout_rate

        self.conv1 = None
        self.bn1 = None
        self.conv2 = None
        self.bn2 = None
        self.attention = None
        self.shortcut = None
        self.dropout = None

    def build(self, input_shape):
        in_channels = input_shape[-1]

        self.conv1 = tf.keras.layers.Conv2D(
            self.filters,
            self.kernel_size,
            strides=self.strides,
            padding="same",
            use_bias=False,
            name="conv1",
        )
        self.bn1 = tf.keras.layers.BatchNormalization(name="bn1")

        self.conv2 = tf.keras.layers.Conv2D(
            self.filters,
            self.kernel_size,
            strides=1,
            padding="same",
            use_bias=False,
            name="conv2",
        )
        self.bn2 = tf.keras.layers.BatchNormalization(name="bn2")

        if self.use_attention:
            self.attention = SpatialAttention(name="spatial_att")

        if self.dropout_rate > 0.0:
            self.dropout = tf.keras.layers.Dropout(self.dropout_rate)

        if self.strides != 1 or in_channels != self.filters:
            self.shortcut = tf.keras.Sequential([
                tf.keras.layers.Conv2D(
                    self.filters,
                    kernel_size=1,
                    strides=self.strides,
                    padding="same",
                    use_bias=False,
                    name="shortcut_conv",
                ),
                tf.keras.layers.BatchNormalization(name="shortcut_bn"),
            ], name="shortcut")
        else:
            self.shortcut = tf.keras.layers.Identity(name="shortcut_identity")

        super().build(input_shape)

    def call(self, inputs, training: Optional[bool] = None):
        residual = self.shortcut(inputs, training=training)

        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = tf.nn.gelu(x)

        if self.dropout is not None:
            x = self.dropout(x, training=training)

        x = self.conv2(x)
        x = self.bn2(x, training=training)

        if self.attention is not None:
            x = self.attention(x, training=training)

        out = tf.nn.gelu(x + residual)
        return out

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "strides": self.strides,
            "use_attention": self.use_attention,
            "dropout_rate": self.dropout_rate,
        })
        return config


@tf.keras.utils.register_keras_serializable(package="TensorEdge")
class BottleneckFusion(tf.keras.layers.Layer):
    """
    Multi-Task Bottleneck: creates a compact latent embedding and a contrastive projection head.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        projection_dim: int = 64,
        name: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.latent_dim = latent_dim
        self.projection_dim = projection_dim

        self.global_pool = None
        self.dense_latent = None
        self.dense_proj = None
        self.dense_expand = None
        self.norm = None

    def build(self, input_shape):
        self.global_pool = tf.keras.layers.GlobalAveragePooling2D(name="gap")
        self.dense_latent = tf.keras.layers.Dense(
            self.latent_dim, activation="gelu", name="latent_dense"
        )
        self.norm = tf.keras.layers.LayerNormalization(name="latent_norm")
        self.dense_proj = tf.keras.layers.Dense(
            self.projection_dim, activation=None, name="proj_head"
        )
        # Expand back to spatial dimensions for decoder
        self.dense_expand = tf.keras.layers.Dense(
            input_shape[1] * input_shape[2] * self.latent_dim // 4,
            activation="gelu",
            name="expand_dense",
        )
        super().build(input_shape)

    def call(self, inputs, training: Optional[bool] = None):
        # spatial shape: [B, H, W, C]
        pooled = self.global_pool(inputs)
        latent = self.dense_latent(pooled)
        latent = self.norm(latent)

        # Contrastive / similarity projection head (L2 normalized)
        proj = self.dense_proj(latent)
        proj = tf.math.l2_normalize(proj, axis=-1, name="l2_proj")

        return latent, proj

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "latent_dim": self.latent_dim,
            "projection_dim": self.projection_dim,
        })
        return config
