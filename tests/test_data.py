"""
Unit tests for procedural synthetic data generation, tf.data pipeline, and TFRecords.
"""

import os
import pytest
import numpy as np
import tensorflow as tf

from tensoredge.data.synthetic import SyntheticDefectGenerator
from tensoredge.data.tfrecords import TFRecordPipeline
from tensoredge.data.dataset import create_tfdata_pipeline


def test_synthetic_defect_generator_shapes_and_types():
    gen = SyntheticDefectGenerator(height=64, width=64, seed=42)

    # Test nominal sample
    img, mask, label, d_type = gen.generate_sample(is_anomalous=False)
    assert img.shape == (64, 64, 3)
    assert mask.shape == (64, 64, 1)
    assert label == 0.0
    assert d_type == "nominal"
    assert np.all(mask == 0.0)

    # Test anomalous sample
    img_a, mask_a, label_a, d_type_a = gen.generate_sample(is_anomalous=True)
    assert img_a.shape == (64, 64, 3)
    assert mask_a.shape == (64, 64, 1)
    assert label_a == 1.0
    assert d_type_a in ["scratch", "void", "crack", "stain"]
    assert np.any(mask_a > 0.0)


def test_tfrecord_serialization_roundtrip(tmp_path):
    gen = SyntheticDefectGenerator(height=32, width=32, seed=12)
    images, masks, labels, defect_types = gen.generate_batch(10, anomaly_ratio=0.5)

    pipeline = TFRecordPipeline(image_shape=(32, 32, 3))
    tfrecord_file = str(tmp_path / "test.tfrecord")

    # Write
    count = pipeline.write_tfrecord(tfrecord_file, images, masks, labels, defect_types)
    assert count == 10
    assert os.path.exists(tfrecord_file)

    # Read back through tf.data
    ds = pipeline.load_dataset(tfrecord_file, batch_size=4, is_training=False)
    batch_count = 0
    for inp, tgt in ds:
        assert "image" in inp
        assert "mask" in tgt
        assert "label" in tgt
        batch_count += 1
    assert batch_count == 3  # 10 / 4 = 3 batches


def test_tfdata_pipeline_batching_and_augmentation():
    gen = SyntheticDefectGenerator(height=32, width=32, seed=7)
    images, masks, labels, _ = gen.generate_batch(16, anomaly_ratio=0.5)

    ds = create_tfdata_pipeline(
        images, masks, labels,
        batch_size=4,
        is_training=True,
        augment_config={"random_flip_horizontal": True, "random_flip_vertical": True},
    )

    for inp, tgt in ds.take(1):
        assert inp["image"].shape == (4, 32, 32, 3)
        assert tgt["label"].shape == (4, 1)
        assert tgt["mask"].shape == (4, 32, 32, 1)
