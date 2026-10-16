"""
Advanced Custom TensorFlow Loss Functions.
Includes Structural Similarity (SSIM) Loss, Focal Binary Loss,
and Multi-Task Homoscedastic Uncertainty Weighting.
"""

from typing import Dict, Any, Optional
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="TensorEdge")
class StructuralSimilarityLoss(tf.keras.losses.Loss):
    """
    Structural Similarity Index Measure (SSIM) Loss.
    Penalizes degradation in luminance, contrast, and structural texture:
    L_SSIM = 1.0 - SSIM(y_true, y_pred)
    """

    def __init__(
        self,
        max_val: float = 1.0,
        filter_size: int = 11,
        filter_sigma: float = 1.5,
        name: str = "ssim_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.max_val = max_val
        self.filter_size = filter_size
        self.filter_sigma = filter_sigma

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        ssim_val = tf.image.ssim(
            y_true,
            y_pred,
            max_val=self.max_val,
            filter_size=self.filter_size,
            filter_sigma=self.filter_sigma,
        )
        return tf.reduce_mean(1.0 - ssim_val)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "max_val": self.max_val,
            "filter_size": self.filter_size,
            "filter_sigma": self.filter_sigma,
        })
        return config


@tf.keras.utils.register_keras_serializable(package="TensorEdge")
class FocalAnomalyLoss(tf.keras.losses.Loss):
    """
    Focal Loss for Imbalanced Binary Anomaly Classification:
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    Down-weights easy nominal examples to focus gradient updates on hard defect cases.
    """

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        from_logits: bool = False,
        name: str = "focal_anomaly_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(y_true, tf.float32)

        if self.from_logits:
            p = tf.nn.sigmoid(y_pred)
        else:
            p = y_pred

        # Numerical stability clamp
        p = tf.clip_by_value(p, 1e-7, 1.0 - 1e-7)

        # Calculate focal weights
        p_t = y_true * p + (1.0 - y_true) * (1.0 - p)
        alpha_t = y_true * self.alpha + (1.0 - y_true) * (1.0 - self.alpha)

        focal_weight = alpha_t * tf.pow(1.0 - p_t, self.gamma)
        bce = -tf.math.log(p_t)

        return tf.reduce_mean(focal_weight * bce)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "alpha": self.alpha,
            "gamma": self.gamma,
            "from_logits": self.from_logits,
        })
        return config


@tf.keras.utils.register_keras_serializable(package="TensorEdge")
class MultiTaskCompositeLoss(tf.keras.losses.Loss):
    """
    Multi-Task Loss Balancing for TensorEdge-Vision.
    Combines:
      1. Structural SSIM Loss
      2. Pixel-wise L1 Reconstruction Loss
      3. Focal Anomaly Classification Loss
      4. Latent Space Contrastive / Regularization Penalty
    Supports Kendall-Gal Homoscedastic Uncertainty Weighting.
    """

    def __init__(
        self,
        w_ssim: float = 0.5,
        w_l1: float = 0.3,
        w_focal: float = 0.2,
        w_latent: float = 0.1,
        use_uncertainty_weighting: bool = False,
        name: str = "multitask_composite_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.w_ssim = w_ssim
        self.w_l1 = w_l1
        self.w_focal = w_focal
        self.w_latent = w_latent
        self.use_uncertainty_weighting = use_uncertainty_weighting

        self.ssim_fn = StructuralSimilarityLoss()
        self.focal_fn = FocalAnomalyLoss()

        # Learnable log variances if uncertainty weighting is active
        if use_uncertainty_weighting:
            self.log_var_ssim = tf.Variable(0.0, trainable=True, name="log_var_ssim")
            self.log_var_l1 = tf.Variable(0.0, trainable=True, name="log_var_l1")
            self.log_var_focal = tf.Variable(0.0, trainable=True, name="log_var_focal")
            self.log_var_latent = tf.Variable(0.0, trainable=True, name="log_var_latent")

    def compute_loss_dict(
        self,
        targets: Dict[str, tf.Tensor],
        predictions: Dict[str, tf.Tensor],
    ) -> Dict[str, tf.Tensor]:
        """Calculates total loss and individual loss components."""
        image_true = targets["image"]
        label_true = targets["label"]

        image_pred = predictions["reconstruction"]
        anomaly_pred = predictions["anomaly_score"]
        projection_pred = predictions["projection"]

        # Component 1: SSIM loss
        loss_ssim = self.ssim_fn(image_true, image_pred)

        # Component 2: Multi-Scale L1 Pixel Loss
        loss_l1 = tf.reduce_mean(tf.abs(image_true - image_pred))

        # Component 3: Focal Anomaly Loss
        loss_focal = self.focal_fn(label_true, anomaly_pred)

        # Component 4: Latent space dispersion / contrastive loss
        proj_norm = tf.math.l2_normalize(projection_pred, axis=-1)
        sim_matrix = tf.matmul(proj_norm, proj_norm, transpose_b=True)
        loss_latent = tf.reduce_mean(tf.square(sim_matrix - tf.eye(tf.shape(sim_matrix)[0])))

        if self.use_uncertainty_weighting:
            total_loss = (
                tf.exp(-self.log_var_ssim) * loss_ssim + 0.5 * self.log_var_ssim +
                tf.exp(-self.log_var_l1) * loss_l1 + 0.5 * self.log_var_l1 +
                tf.exp(-self.log_var_focal) * loss_focal + 0.5 * self.log_var_focal +
                tf.exp(-self.log_var_latent) * loss_latent + 0.5 * self.log_var_latent
            )
        else:
            total_loss = (
                self.w_ssim * loss_ssim +
                self.w_l1 * loss_l1 +
                self.w_focal * loss_focal +
                self.w_latent * loss_latent
            )

        return {
            "total_loss": total_loss,
            "loss_ssim": loss_ssim,
            "loss_l1": loss_l1,
            "loss_focal": loss_focal,
            "loss_latent": loss_latent,
        }

    def call(
        self,
        targets: Dict[str, tf.Tensor],
        predictions: Dict[str, tf.Tensor],
    ) -> tf.Tensor:
        loss_dict = self.compute_loss_dict(targets, predictions)
        return loss_dict["total_loss"]

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({
            "w_ssim": self.w_ssim,
            "w_l1": self.w_l1,
            "w_focal": self.w_focal,
            "w_latent": self.w_latent,
            "use_uncertainty_weighting": self.use_uncertainty_weighting,
        })
        return config
