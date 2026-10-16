"""
High-Performance TFRecord Serialization and Deserialization Pipeline.
Enables zero-copy I/O throughput and binary storage efficiency for large-scale training.
"""

from typing import Tuple, List, Optional, Dict
import os
import tensorflow as tf
import numpy as np


def _bytes_feature(value: bytes) -> tf.train.Feature:
    """Returns a bytes_list from a string / byte."""
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _float_feature(value: float) -> tf.train.Feature:
    """Returns a float_list from a float / double."""
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))


def _int64_feature(value: int) -> tf.train.Feature:
    """Returns an int64_list from a bool / enum / int / uint."""
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


class TFRecordPipeline:
    """
    Manager for serializing image-mask-label pairs into TFRecord binary files
    and deserializing them into high-speed tf.data pipelines.
    """

    def __init__(self, image_shape: Tuple[int, int, int] = (128, 128, 3)):
        self.image_shape = image_shape

    def serialize_example(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        label: float,
        defect_type: str,
    ) -> bytes:
        """Converts raw numpy arrays into a serialized tf.train.Example protocol buffer."""
        image_bytes = tf.io.serialize_tensor(tf.cast(image, tf.float32)).numpy()
        mask_bytes = tf.io.serialize_tensor(tf.cast(mask, tf.float32)).numpy()

        feature = {
            "image_raw": _bytes_feature(image_bytes),
            "mask_raw": _bytes_feature(mask_bytes),
            "label": _float_feature(float(label)),
            "defect_type": _bytes_feature(defect_type.encode("utf-8")),
            "height": _int64_feature(self.image_shape[0]),
            "width": _int64_feature(self.image_shape[1]),
            "channels": _int64_feature(self.image_shape[2]),
        }

        example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
        return example_proto.SerializeToString()

    def write_tfrecord(
        self,
        filepath: str,
        images: np.ndarray,
        masks: np.ndarray,
        labels: np.ndarray,
        defect_types: List[str],
    ) -> int:
        """Writes an array of samples into a TFRecord file on disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        count = 0

        # Enable gzip compression for storage efficiency
        options = tf.io.TFRecordOptions(compression_type="GZIP")
        with tf.io.TFRecordWriter(filepath, options=options) as writer:
            for i in range(len(images)):
                example_bytes = self.serialize_example(
                    image=images[i],
                    mask=masks[i],
                    label=float(labels[i][0] if len(labels[i].shape) > 0 else labels[i]),
                    defect_type=defect_types[i],
                )
                writer.write(example_bytes)
                count += 1

        return count

    def parse_example_fn(self, example_proto: tf.Tensor) -> Tuple[Dict[str, tf.Tensor], Dict[str, tf.Tensor]]:
        """
        Parses a single tf.train.Example from binary record.
        Returns:
          inputs: {"image": [H, W, 3]}
          targets: {"image": [H, W, 3], "label": [1], "mask": [H, W, 1]}
        """
        feature_description = {
            "image_raw": tf.io.FixedLenFeature([], tf.string),
            "mask_raw": tf.io.FixedLenFeature([], tf.string),
            "label": tf.io.FixedLenFeature([], tf.float32),
            "defect_type": tf.io.FixedLenFeature([], tf.string),
            "height": tf.io.FixedLenFeature([], tf.int64),
            "width": tf.io.FixedLenFeature([], tf.int64),
            "channels": tf.io.FixedLenFeature([], tf.int64),
        }

        parsed = tf.io.parse_single_example(example_proto, feature_description)

        # Deserialize tensors
        image = tf.io.parse_tensor(parsed["image_raw"], out_type=tf.float32)
        mask = tf.io.parse_tensor(parsed["mask_raw"], out_type=tf.float32)

        image = tf.reshape(image, self.image_shape)
        mask = tf.reshape(mask, (self.image_shape[0], self.image_shape[1], 1))
        label = tf.reshape(parsed["label"], (1,))

        inputs = {"image": image}
        targets = {
            "image": image,  # Autoencoder target is reconstructing the input
            "label": label,
            "mask": mask,
        }
        return inputs, targets

    def load_dataset(
        self,
        filepath: str,
        batch_size: int = 32,
        is_training: bool = True,
        shuffle_buffer: int = 1024,
    ) -> tf.data.Dataset:
        """
        Builds an optimized tf.data.TFRecordDataset with parallel decompression,
        prefetching, and deterministic batching.
        """
        dataset = tf.data.TFRecordDataset(filepath, compression_type="GZIP", num_parallel_reads=tf.data.AUTOTUNE)

        if is_training:
            dataset = dataset.shuffle(shuffle_buffer, reshuffle_each_iteration=True)

        dataset = dataset.map(self.parse_example_fn, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.batch(batch_size, drop_remainder=is_training)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        return dataset
