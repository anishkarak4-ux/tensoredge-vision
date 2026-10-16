"""
TensorEdgeAnomalyNet: Subclassed Multi-Task Deep Neural Architecture.
Combines Autoencoding Reconstruction, Spatial Attention Skip Connections,
and Latent Contrastive Representation for Edge Defect Localization.
"""

from typing import Dict, Any, Tuple, Optional
import tensorflow as tf

from tensoredge.core.layers import (
    ResidualConvBlock,
    SpatialAttention,
    BottleneckFusion,
)


@tf.keras.utils.register_keras_serializable(package="TensorEdge")
class TensorEdgeAnomalyNet(tf.keras.Model):
    """
    Subclassed TensorFlow Keras Model for Multi-Task Anomaly Detection.
    Outputs:
      1. Reconstructed Image (pixel-level structural reconstruction)
      2. Frame Anomaly Probability (scalar classification score)
      3. Latent Contrastive Embedding (unit-normalized representation)
    """

    def __init__(
        self,
        base_filters: int = 32,
        latent_dim: int = 128,
        projection_dim: int = 64,
        use_spatial_attention: bool = True,
        dropout_rate: float = 0.1,
        name: str = "TensorEdgeAnomalyNet",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.base_filters = base_filters
        self.latent_dim = latent_dim
        self.projection_dim = projection_dim
        self.use_spatial_attention = use_spatial_attention
        self.dropout_rate = dropout_rate

        # Encoder stages
        self.enc_block1 = ResidualConvBlock(
            filters=base_filters,
            strides=1,
            use_attention=False,
            dropout_rate=dropout_rate,
            name="enc_block1",
        )
        self.down1 = tf.keras.layers.Conv2D(
            base_filters, kernel_size=3, strides=2, padding="same", name="down1"
        )

        self.enc_block2 = ResidualConvBlock(
            filters=base_filters * 2,
            strides=1,
            use_attention=use_spatial_attention,
            dropout_rate=dropout_rate,
            name="enc_block2",
        )
        self.down2 = tf.keras.layers.Conv2D(
            base_filters * 2, kernel_size=3, strides=2, padding="same", name="down2"
        )

        self.enc_block3 = ResidualConvBlock(
            filters=base_filters * 4,
            strides=1,
            use_attention=use_spatial_attention,
            dropout_rate=dropout_rate,
            name="enc_block3",
        )
        self.down3 = tf.keras.layers.Conv2D(
            base_filters * 4, kernel_size=3, strides=2, padding="same", name="down3"
        )

        # Bottleneck & Latent Fusion
        self.bottleneck = ResidualConvBlock(
            filters=base_filters * 8,
            strides=1,
            use_attention=use_spatial_attention,
            dropout_rate=dropout_rate,
            name="bottleneck_block",
        )
        self.fusion = BottleneckFusion(
            latent_dim=latent_dim,
            projection_dim=projection_dim,
            name="bottleneck_fusion",
        )

        # Anomaly Classification Head (MLP from latent space)
        self.classifier_dense1 = tf.keras.layers.Dense(
            64, activation="gelu", name="cls_dense1"
        )
        self.classifier_dropout = tf.keras.layers.Dropout(0.2, name="cls_dropout")
        self.classifier_head = tf.keras.layers.Dense(
            1, activation="sigmoid", name="anomaly_score"
        )

        # Decoder stages with Skip Connections
        self.up3 = tf.keras.layers.Conv2DTranspose(
            base_filters * 4, kernel_size=3, strides=2, padding="same", name="up3"
        )
        self.dec_block3 = ResidualConvBlock(
            filters=base_filters * 4,
            strides=1,
            use_attention=use_spatial_attention,
            name="dec_block3",
        )

        self.up2 = tf.keras.layers.Conv2DTranspose(
            base_filters * 2, kernel_size=3, strides=2, padding="same", name="up2"
        )
        self.dec_block2 = ResidualConvBlock(
            filters=base_filters * 2,
            strides=1,
            use_attention=use_spatial_attention,
            name="dec_block2",
        )

        self.up1 = tf.keras.layers.Conv2DTranspose(
            base_filters, kernel_size=3, strides=2, padding="same", name="up1"
        )
        self.dec_block1 = ResidualConvBlock(
            filters=base_filters,
            strides=1,
            use_attention=False,
            name="dec_block1",
        )

        # Final Reconstruction Projection (RGB output with sigmoid [0, 1])
        self.recon_head = tf.keras.layers.Conv2D(
            3, kernel_size=3, strides=1, padding="same", activation="sigmoid", name="recon_head"
        )

    def call(
        self,
        inputs: tf.Tensor,
        training: Optional[bool] = None,
    ) -> Dict[str, tf.Tensor]:
        # Stage 1: Level 1 (Full resolution)
        e1 = self.enc_block1(inputs, training=training)
        d1 = self.down1(e1)

        # Stage 2: Level 2 (1/2 resolution)
        e2 = self.enc_block2(d1, training=training)
        d2 = self.down2(e2)

        # Stage 3: Level 3 (1/4 resolution)
        e3 = self.enc_block3(d2, training=training)
        d3 = self.down3(e3)

        # Bottleneck (1/8 resolution)
        b = self.bottleneck(d3, training=training)
        latent, proj = self.fusion(b, training=training)

        # Frame-level anomaly classification
        cls_feat = self.classifier_dense1(latent)
        cls_feat = self.classifier_dropout(cls_feat, training=training)
        anomaly_score = self.classifier_head(cls_feat)

        # Decoder with U-Net Skip Connections
        u3 = self.up3(b)
        u3 = tf.concat([u3, e3], axis=-1)
        dec3 = self.dec_block3(u3, training=training)

        u2 = self.up2(dec3)
        u2 = tf.concat([u2, e2], axis=-1)
        dec2 = self.dec_block2(u2, training=training)

        u1 = self.up1(dec2)
        u1 = tf.concat([u1, e1], axis=-1)
        dec1 = self.dec_block1(u1, training=training)

        # Final Reconstruction
        reconstruction = self.recon_head(dec1)

        return {
            "reconstruction": reconstruction,
            "anomaly_score": anomaly_score,
            "projection": proj,
            "latent": latent,
        }

    @tf.function
    def compute_anomaly_map(self, inputs: tf.Tensor) -> tf.Tensor:
        """
        Computes spatial pixel-level defect heatmaps using normalized L1 reconstruction error.
        Guarantees 100% native TFLite compatibility across microcontrollers and edge CPUs.
        Inputs: [B, H, W, 3] in [0, 1] range.
        Returns: [B, H, W, 1] normalized anomaly heatmaps in [0, 1].
        """
        outputs = self(inputs, training=False)
        recon = outputs["reconstruction"]

        # Pixel-wise L1 absolute difference across RGB channels
        l1_diff = tf.reduce_mean(tf.abs(inputs - recon), axis=-1, keepdims=True)

        # Min-max normalization per sample with numerical stability epsilon
        min_val = tf.reduce_min(l1_diff, axis=[1, 2, 3], keepdims=True)
        max_val = tf.reduce_max(l1_diff, axis=[1, 2, 3], keepdims=True)
        norm_map = (l1_diff - min_val) / (max_val - min_val + 1e-6)

        return norm_map

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "base_filters": self.base_filters,
            "latent_dim": self.latent_dim,
            "projection_dim": self.projection_dim,
            "use_spatial_attention": self.use_spatial_attention,
            "dropout_rate": self.dropout_rate,
        })
        return config


def create_inference_signature(
    model: TensorEdgeAnomalyNet,
    input_shape: Tuple[int, int, int] = (128, 128, 3),
):
    """
    Creates a concrete TensorFlow serving signature for production export.
    """
    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[None, *input_shape], dtype=tf.float32, name="image_input")
        ]
    )
    def serve(image_input):
        outputs = model(image_input, training=False)
        anomaly_map = model.compute_anomaly_map(image_input)
        return {
            "reconstruction": outputs["reconstruction"],
            "anomaly_score": outputs["anomaly_score"],
            "anomaly_map": anomaly_map,
        }

    return serve
