"""
Unit tests for MVTec AD industrial benchmark dataset adapter.
"""

import os
import pytest
import numpy as np
import tensorflow as tf

from tensoredge.data.mvtec import MVTecDatasetAdapter


def test_mvtec_discovery_and_loading(tmp_path):
    root_dir = str(tmp_path / "mvtec_root")
    os.makedirs(root_dir, exist_ok=True)

    # Create mock MVTec category
    MVTecDatasetAdapter.create_mock_mvtec(root_dir, category="wafer_chip")

    adapter = MVTecDatasetAdapter(root_dir=root_dir, target_shape=(32, 32))
    categories = adapter.discover_categories()

    assert "wafer_chip" in categories
    assert len(categories) == 1

    # Load train split (nominal only)
    train_imgs, train_masks, train_labels, train_types = adapter.load_category(
        "wafer_chip", split="train"
    )
    assert train_imgs.shape == (5, 32, 32, 3)
    assert train_masks.shape == (5, 32, 32, 1)
    assert np.all(train_labels == 0.0)
    assert np.all(train_masks == 0.0)
    assert all(t == "good" for t in train_types)

    # Load test split (nominal + anomalous)
    test_imgs, test_masks, test_labels, test_types = adapter.load_category(
        "wafer_chip", split="test"
    )
    assert test_imgs.shape == (6, 32, 32, 3) # 3 good + 3 scratch
    assert test_masks.shape == (6, 32, 32, 1)
    assert test_labels.shape == (6, 1)
    assert np.sum(test_labels == 1.0) == 3
    assert np.sum(test_labels == 0.0) == 3

    # Verify that scratch masks contain defect annotations
    scratch_masks = [test_masks[i] for i, t in enumerate(test_types) if t == "scratch"]
    assert len(scratch_masks) == 3
    for sm in scratch_masks:
        assert np.any(sm > 0.0)

    # Test tf.data pipeline creation
    ds = adapter.to_tfdata_pipeline("wafer_chip", split="test", batch_size=2)
    for inp, tgt in ds.take(1):
        assert inp["image"].shape == (2, 32, 32, 3)
        assert tgt["label"].shape == (2, 1)
        assert tgt["mask"].shape == (2, 32, 32, 1)
