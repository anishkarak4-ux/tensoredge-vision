"""
Subclassed Custom Learning Rate Schedules.
Implements Linear Warmup followed by Cosine Annealing Decay for stable convergence.
"""

from typing import Dict, Any
import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="TensorEdge")
class CosineDecayWithWarmup(tf.keras.optimizers.schedules.LearningRateSchedule):
    """
    Learning rate schedule with linear warmup and cosine decay.
    For step < warmup_steps:
      lr = initial_lr * (step / warmup_steps)
    For step >= warmup_steps:
      lr = min_lr + 0.5 * (initial_lr - min_lr) * (1 + cos(pi * (step - warmup) / (total - warmup)))
    """

    def __init__(
        self,
        initial_learning_rate: float,
        decay_steps: int,
        warmup_steps: int,
        min_learning_rate: float = 1e-6,
        name: str = "CosineDecayWithWarmup",
    ):
        super().__init__()
        self.initial_learning_rate = tf.cast(initial_learning_rate, tf.float32)
        self.decay_steps = tf.cast(decay_steps, tf.float32)
        self.warmup_steps = tf.cast(warmup_steps, tf.float32)
        self.min_learning_rate = tf.cast(min_learning_rate, tf.float32)
        self.name = name

    def __call__(self, step: tf.Tensor) -> tf.Tensor:
        step = tf.cast(step, tf.float32)

        # Warmup phase
        warmup_lr = self.initial_learning_rate * (step / tf.maximum(self.warmup_steps, 1.0))

        # Cosine decay phase
        progress = (step - self.warmup_steps) / tf.maximum(
            self.decay_steps - self.warmup_steps, 1.0
        )
        progress = tf.clip_by_value(progress, 0.0, 1.0)
        cosine_decay = 0.5 * (1.0 + tf.cos(np.pi * progress))
        decayed_lr = (
            self.min_learning_rate
            + (self.initial_learning_rate - self.min_learning_rate) * cosine_decay
        )

        return tf.where(step < self.warmup_steps, warmup_lr, decayed_lr)

    def get_config(self) -> Dict[str, Any]:
        return {
            "initial_learning_rate": float(self.initial_learning_rate.numpy())
            if isinstance(self.initial_learning_rate, tf.Tensor)
            else float(self.initial_learning_rate),
            "decay_steps": int(self.decay_steps.numpy())
            if isinstance(self.decay_steps, tf.Tensor)
            else int(self.decay_steps),
            "warmup_steps": int(self.warmup_steps.numpy())
            if isinstance(self.warmup_steps, tf.Tensor)
            else int(self.warmup_steps),
            "min_learning_rate": float(self.min_learning_rate.numpy())
            if isinstance(self.min_learning_rate, tf.Tensor)
            else float(self.min_learning_rate),
            "name": self.name,
        }
