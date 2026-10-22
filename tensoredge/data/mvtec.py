"""
MVTec Anomaly Detection (MVTec AD) Industrial Benchmark Dataset Adapter.
Provides automated dataset discovery, multi-class defect loading,
ground-truth mask alignment, and tf.data pipeline creation for industrial manufacturing benchmarks.
"""

from typing import Tuple, List, Dict, Optional
import os
import glob
import numpy as np
from PIL import Image
import tensorflow as tf

from tensoredge.data.dataset import create_tfdata_pipeline


class MVTecDatasetAdapter:
    """
    Adapter for the standard MVTec AD manufacturing anomaly detection benchmark.
    Category examples: bottle, cable, capsule, grid, metal_nut, pill, transistor, wood.
    """

    def __init__(
        self,
        root_dir: str,
        target_shape: Tuple[int, int] = (128, 128),
    ):
        self.root_dir = root_dir
        self.target_shape = target_shape

    def discover_categories(self) -> List[str]:
        """Scans the root directory for valid MVTec AD category folders."""
        if not os.path.exists(self.root_dir):
            return []

        categories = []
        for entry in os.listdir(self.root_dir):
            cat_path = os.path.join(self.root_dir, entry)
            if os.path.isdir(cat_path):
                train_good = os.path.join(cat_path, "train", "good")
                test_dir = os.path.join(cat_path, "test")
                if os.path.exists(train_good) and os.path.exists(test_dir):
                    categories.append(entry)
        return sorted(categories)

    def load_category(
        self,
        category: str,
        split: str = "train",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Loads images, ground-truth masks, and labels for a specific MVTec category.
        Returns:
          images: [N, H, W, 3] float32 in [0, 1]
          masks: [N, H, W, 1] float32 in {0, 1}
          labels: [N, 1] float32 (1.0 for anomalous, 0.0 for nominal)
          defect_types: List[str] descriptor per sample
        """
        cat_path = os.path.join(self.root_dir, category)
        if not os.path.exists(cat_path):
            raise FileNotFoundError(f"Category '{category}' not found under {self.root_dir}")

        images_list: List[np.ndarray] = []
        masks_list: List[np.ndarray] = []
        labels_list: List[float] = []
        defect_types_list: List[str] = []

        h, w = self.target_shape

        if split == "train":
            # Training split: strictly nominal (good) samples
            good_dir = os.path.join(cat_path, "train", "good")
            img_files = sorted(
                glob.glob(os.path.join(good_dir, "*.png")) +
                glob.glob(os.path.join(good_dir, "*.jpg"))
            )

            for path in img_files:
                img = self._load_and_resize_image(path)
                zero_mask = np.zeros((h, w, 1), dtype=np.float32)

                images_list.append(img)
                masks_list.append(zero_mask)
                labels_list.append(0.0)
                defect_types_list.append("good")

        elif split == "test":
            test_dir = os.path.join(cat_path, "test")
            gt_dir = os.path.join(cat_path, "ground_truth")

            for defect_folder in sorted(os.listdir(test_dir)):
                sub_path = os.path.join(test_dir, defect_folder)
                if not os.path.isdir(sub_path):
                    continue

                is_nominal = (defect_folder == "good")
                img_files = sorted(
                    glob.glob(os.path.join(sub_path, "*.png")) +
                    glob.glob(os.path.join(sub_path, "*.jpg"))
                )

                for img_path in img_files:
                    img = self._load_and_resize_image(img_path)
                    stem = os.path.splitext(os.path.basename(img_path))[0]

                    if is_nominal:
                        mask = np.zeros((h, w, 1), dtype=np.float32)
                        label = 0.0
                    else:
                        label = 1.0
                        # Locate corresponding ground truth mask
                        mask_pattern = os.path.join(gt_dir, defect_folder, f"{stem}_mask.png")
                        fallback_pattern = os.path.join(gt_dir, defect_folder, f"{stem}.png")

                        if os.path.exists(mask_pattern):
                            mask = self._load_and_resize_mask(mask_pattern)
                        elif os.path.exists(fallback_pattern):
                            mask = self._load_and_resize_mask(fallback_pattern)
                        else:
                            mask = np.zeros((h, w, 1), dtype=np.float32)

                    images_list.append(img)
                    masks_list.append(mask)
                    labels_list.append(label)
                    defect_types_list.append(defect_folder)

        else:
            raise ValueError(f"Invalid split '{split}'. Must be 'train' or 'test'.")

        images_arr = np.array(images_list, dtype=np.float32) if images_list else np.empty((0, h, w, 3), dtype=np.float32)
        masks_arr = np.array(masks_list, dtype=np.float32) if masks_list else np.empty((0, h, w, 1), dtype=np.float32)
        labels_arr = np.array(labels_list, dtype=np.float32).reshape((-1, 1)) if labels_list else np.empty((0, 1), dtype=np.float32)

        return images_arr, masks_arr, labels_arr, defect_types_list

    def to_tfdata_pipeline(
        self,
        category: str,
        split: str = "train",
        batch_size: int = 32,
        is_training: Optional[bool] = None,
    ) -> tf.data.Dataset:
        """Loads category split and constructs an optimized tf.data.Dataset."""
        if is_training is None:
            is_training = (split == "train")

        images, masks, labels, _ = self.load_category(category, split=split)
        return create_tfdata_pipeline(
            images, masks, labels, batch_size=batch_size, is_training=is_training
        )

    def _load_and_resize_image(self, path: str) -> np.ndarray:
        with Image.open(path) as pil_img:
            pil_img = pil_img.convert("RGB").resize(self.target_shape, Image.Resampling.BILINEAR)
            arr = np.array(pil_img, dtype=np.float32) / 255.0
            return arr

    def _load_and_resize_mask(self, path: str) -> np.ndarray:
        with Image.open(path) as pil_img:
            pil_img = pil_img.convert("L").resize(self.target_shape, Image.Resampling.NEAREST)
            arr = (np.array(pil_img, dtype=np.float32) > 127).astype(np.float32)
            return arr[:, :, np.newaxis]

    @staticmethod
    def create_mock_mvtec(base_dir: str, category: str = "wafer_chip") -> str:
        """
        Creates a mock MVTec AD folder structure with procedural images for testing and CI.
        """
        cat_dir = os.path.join(base_dir, category)
        train_good = os.path.join(cat_dir, "train", "good")
        test_good = os.path.join(cat_dir, "test", "good")
        test_scratch = os.path.join(cat_dir, "test", "scratch")
        gt_scratch = os.path.join(cat_dir, "ground_truth", "scratch")

        for d in [train_good, test_good, test_scratch, gt_scratch]:
            os.makedirs(d, exist_ok=True)

        # Generate sample images
        def _save_img(path, color):
            img = Image.new("RGB", (64, 64), color=color)
            img.save(path)

        def _save_mask(path):
            mask = Image.new("L", (64, 64), color=0)
            # Add a white stripe
            for x in range(20, 30):
                for y in range(10, 50):
                    mask.putpixel((x, y), 255)
            mask.save(path)

        for i in range(5):
            _save_img(os.path.join(train_good, f"{i:03d}.png"), (100, 100, 100))
        for i in range(3):
            _save_img(os.path.join(test_good, f"{i:03d}.png"), (100, 100, 100))
        for i in range(3):
            _save_img(os.path.join(test_scratch, f"{i:03d}.png"), (150, 100, 100))
            _save_mask(os.path.join(gt_scratch, f"{i:03d}_mask.png"))

        return cat_dir
