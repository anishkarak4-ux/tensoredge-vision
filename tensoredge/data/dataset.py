"""
High-Throughput tf.data Pipeline with Vectorized TensorFlow Image Augmentations.
Leverages tf.data.AUTOTUNE, multi-threaded mapping, and deterministic batching.
"""

from typing import Any

import numpy as np
import tensorflow as tf


class AugmentationPipeline:
    """
    Pure TensorFlow GPU/CPU accelerated data augmentation graph.
    Avoids Python GIL bottlenecks by staying strictly inside TensorFlow operations.
    """

    def __init__(
        self,
        flip_horizontal: bool = True,
        flip_vertical: bool = True,
        brightness_delta: float = 0.08,
        contrast_range: tuple[float, float] = (0.85, 1.15),
    ):
        self.flip_horizontal = flip_horizontal
        self.flip_vertical = flip_vertical
        self.brightness_delta = brightness_delta
        self.contrast_range = contrast_range

    @tf.function
    def augment(
        self,
        inputs: dict[str, tf.Tensor],
        targets: dict[str, tf.Tensor],
    ) -> tuple[dict[str, tf.Tensor], dict[str, tf.Tensor]]:
        image = inputs["image"]
        mask = targets["mask"]

        # Synchronized geometric transformations (must apply identical flips to image and mask)
        if self.flip_horizontal:  # noqa: SIM102 - Python flag stays outside the tensor condition
            if tf.random.uniform(()) > 0.5:
                image = tf.image.flip_left_right(image)
                mask = tf.image.flip_left_right(mask)

        if self.flip_vertical:  # noqa: SIM102 - Python flag stays outside the tensor condition
            if tf.random.uniform(()) > 0.5:
                image = tf.image.flip_up_down(image)
                mask = tf.image.flip_up_down(mask)

        # Photometric augmentations on image only (mask remains invariant)
        if self.brightness_delta > 0.0:
            image = tf.image.random_brightness(image, max_delta=self.brightness_delta)

        if self.contrast_range != (1.0, 1.0):
            image = tf.image.random_contrast(
                image, lower=self.contrast_range[0], upper=self.contrast_range[1]
            )

        image = tf.clip_by_value(image, 0.0, 1.0)

        new_inputs = {"image": image}
        new_targets = {
            "image": image,
            "label": targets["label"],
            "mask": mask,
        }
        return new_inputs, new_targets


def create_tfdata_pipeline(
    images: np.ndarray,
    masks: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    is_training: bool = True,
    shuffle_buffer: int = 1024,
    augment_config: dict[str, Any] | None = None,
) -> tf.data.Dataset:
    """
    Constructs an optimized tf.data.Dataset from numpy in-memory buffers.
    """
    inputs_dict = {"image": tf.cast(images, tf.float32)}
    targets_dict = {
        "image": tf.cast(images, tf.float32),
        "label": tf.cast(labels, tf.float32),
        "mask": tf.cast(masks, tf.float32),
    }

    dataset = tf.data.Dataset.from_tensor_slices((inputs_dict, targets_dict))

    if is_training:
        dataset = dataset.shuffle(shuffle_buffer, reshuffle_each_iteration=True)

        if augment_config is not None:
            aug = AugmentationPipeline(
                flip_horizontal=augment_config.get("random_flip_horizontal", True),
                flip_vertical=augment_config.get("random_flip_vertical", True),
                brightness_delta=augment_config.get("random_brightness_delta", 0.08),
                contrast_range=(
                    augment_config.get("random_contrast_lower", 0.85),
                    augment_config.get("random_contrast_upper", 1.15),
                ),
            )
            dataset = dataset.map(aug.augment, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.batch(batch_size, drop_remainder=is_training)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset
