"""
Procedural Industrial Surface and Synthetic Defect Generator.
Generates realistic manufacturing inspection surfaces (semiconductor wafer,
brushed metallic sheet, PCB traces) and stochastic micro-defects (scratches,
voids, micro-cracks, contamination stains).
"""

from typing import Tuple, List, Optional
import math
import numpy as np
import cv2


class SyntheticDefectGenerator:
    """
    High-fidelity procedural defect simulator for industrial anomaly detection.
    Generates synthetic samples with exact ground-truth pixel masks and classification labels.
    """

    def __init__(
        self,
        height: int = 128,
        width: int = 128,
        seed: Optional[int] = 42,
    ):
        self.height = height
        self.width = width
        self.rng = np.random.RandomState(seed)

    def generate_surface_texture(self) -> np.ndarray:
        """
        Synthesizes a realistic procedural background texture (brushed metal or wafer grid).
        Returns float32 image in range [0.0, 1.0].
        """
        pattern_type = self.rng.choice(["brushed_metal", "wafer_grid", "composite"])

        if pattern_type == "brushed_metal":
            # Directional high-frequency noise stretched along horizontal axis
            base_color = self.rng.uniform(0.45, 0.65, size=(1, 1, 3))
            noise = self.rng.normal(0.0, 0.08, size=(self.height, self.width // 4, 1))
            noise_stretched = cv2.resize(
                noise, (self.width, self.height), interpolation=cv2.INTER_LINEAR
            )
            if len(noise_stretched.shape) == 2:
                noise_stretched = noise_stretched[:, :, np.newaxis]
            surface = base_color + noise_stretched

        elif pattern_type == "wafer_grid":
            # Grid structure simulating semiconductor wafer or IC die
            base_color = self.rng.uniform(0.3, 0.5, size=(1, 1, 3))
            grid = np.zeros((self.height, self.width, 1), dtype=np.float32)
            step = self.rng.randint(16, 32)
            grid[::step, :, :] = 0.2
            grid[:, ::step, :] = 0.2
            noise = self.rng.normal(0.0, 0.03, size=(self.height, self.width, 1))
            surface = base_color + grid + noise

        else:
            # Low-frequency smooth harmonic waves simulating composite carbon/fiber
            x = np.linspace(0, 4 * np.pi, self.width)
            y = np.linspace(0, 4 * np.pi, self.height)
            xx, yy = np.meshgrid(x, y)
            wave = 0.1 * np.sin(xx) + 0.1 * np.cos(yy)
            base_color = self.rng.uniform(0.4, 0.6, size=(1, 1, 3))
            surface = base_color + wave[:, :, np.newaxis]

        # Add minor Gaussian ambient noise and clip to valid range
        surface += self.rng.normal(0.0, 0.015, size=surface.shape)
        return np.clip(surface.astype(np.float32), 0.0, 1.0)

    def inject_scratch(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Injects a stochastic curved scratch defect."""
        img = image.copy()
        mask = np.zeros((self.height, self.width), dtype=np.uint8)

        # Generate a random multi-segment spline/curve
        num_points = self.rng.randint(3, 6)
        margin_x = max(2, min(10, self.width // 4))
        margin_y = max(2, min(10, self.height // 4))
        x_pts = self.rng.randint(margin_x, max(margin_x + 1, self.width - margin_x), size=num_points)
        y_pts = self.rng.randint(margin_y, max(margin_y + 1, self.height - margin_y), size=num_points)

        thickness = max(1, min(3, self.width // 32))
        intensity = self.rng.choice([0.1, 0.9])  # Dark or bright reflective scratch

        points = np.stack([x_pts, y_pts], axis=1).reshape((-1, 1, 2))
        cv2.polylines(mask, [points], isClosed=False, color=1, thickness=thickness)

        # Apply scratch with smooth boundary falloff
        mask_f = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)[:, :, np.newaxis]
        img = img * (1.0 - mask_f) + intensity * mask_f
        return np.clip(img, 0.0, 1.0), (mask > 0).astype(np.float32)

    def inject_void(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Injects a dark pitting micro-cavity or pinhole void defect."""
        img = image.copy()
        mask = np.zeros((self.height, self.width), dtype=np.uint8)

        margin_x = max(2, min(15, self.width // 4))
        margin_y = max(2, min(15, self.height // 4))
        center_x = self.rng.randint(margin_x, max(margin_x + 1, self.width - margin_x))
        center_y = self.rng.randint(margin_y, max(margin_y + 1, self.height - margin_y))
        radius = max(2, min(8, self.width // 16))

        cv2.circle(mask, (center_x, center_y), radius, color=1, thickness=-1)
        mask_f = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)[:, :, np.newaxis]

        # Voids are typically dark with high contrast
        img = img * (1.0 - 0.85 * mask_f)
        return np.clip(img, 0.0, 1.0), (mask > 0).astype(np.float32)

    def inject_crack(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Injects a branching stochastic micro-crack."""
        img = image.copy()
        mask = np.zeros((self.height, self.width), dtype=np.uint8)

        margin_x = max(2, min(20, self.width // 4))
        margin_y = max(2, min(20, self.height // 4))
        cur_x = self.rng.randint(margin_x, max(margin_x + 1, self.width - margin_x))
        cur_y = self.rng.randint(margin_y, max(margin_y + 1, self.height - margin_y))
        steps = max(10, min(40, self.width // 2))

        for _ in range(steps):
            angle = self.rng.uniform(0, 2 * np.pi)
            dist = self.rng.uniform(1.5, max(2.5, self.width / 25.0))
            next_x = int(np.clip(cur_x + dist * np.cos(angle), 2, self.width - 2))
            next_y = int(np.clip(cur_y + dist * np.sin(angle), 2, self.height - 2))

            cv2.line(mask, (cur_x, cur_y), (next_x, next_y), color=1, thickness=1)
            cur_x, cur_y = next_x, next_y

        mask_f = mask.astype(np.float32)[:, :, np.newaxis]
        img = img * (1.0 - 0.7 * mask_f)
        return np.clip(img, 0.0, 1.0), (mask > 0).astype(np.float32)

    def inject_stain(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Injects an organic contamination blotch or oil stain."""
        img = image.copy()
        mask = np.zeros((self.height, self.width), dtype=np.uint8)

        margin_x = max(2, min(20, self.width // 4))
        margin_y = max(2, min(20, self.height // 4))
        center_x = self.rng.randint(margin_x, max(margin_x + 1, self.width - margin_x))
        center_y = self.rng.randint(margin_y, max(margin_y + 1, self.height - margin_y))
        max_ax = max(3, self.width // 10)
        axes = (self.rng.randint(max(2, max_ax // 2), max_ax + 1), self.rng.randint(max(2, max_ax // 3), max_ax))
        angle = self.rng.randint(0, 180)

        cv2.ellipse(mask, (center_x, center_y), axes, angle, 0, 360, color=1, thickness=-1)
        mask_f = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)[:, :, np.newaxis]

        stain_tint = np.array([0.2, 0.25, 0.15], dtype=np.float32)
        img = img * (1.0 - 0.5 * mask_f) + stain_tint * (0.5 * mask_f)
        return np.clip(img, 0.0, 1.0), (mask > 0).astype(np.float32)

    def generate_sample(
        self, is_anomalous: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, float, str]:
        """
        Generates a single industrial surface inspection sample.
        Returns:
          image: [H, W, 3] float32 in [0, 1]
          mask: [H, W, 1] float32 binary defect map
          label: 1.0 if anomalous, 0.0 if nominal
          defect_type: string descriptor
        """
        surface = self.generate_surface_texture()

        if not is_anomalous:
            mask = np.zeros((self.height, self.width, 1), dtype=np.float32)
            return surface, mask, 0.0, "nominal"

        defect_type = self.rng.choice(["scratch", "void", "crack", "stain"])
        if defect_type == "scratch":
            img, mask = self.inject_scratch(surface)
        elif defect_type == "void":
            img, mask = self.inject_void(surface)
        elif defect_type == "crack":
            img, mask = self.inject_crack(surface)
        else:
            img, mask = self.inject_stain(surface)

        if len(mask.shape) == 2:
            mask = mask[:, :, np.newaxis]

        return img, mask, 1.0, defect_type

    def generate_batch(
        self, num_samples: int, anomaly_ratio: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Generates a batch of synthetic samples.
        """
        images, masks, labels, defect_types = [], [], [], []

        for _ in range(num_samples):
            is_anom = self.rng.rand() < anomaly_ratio
            img, mask, label, d_type = self.generate_sample(is_anomalous=is_anom)
            images.append(img)
            masks.append(mask)
            labels.append(label)
            defect_types.append(d_type)

        return (
            np.array(images, dtype=np.float32),
            np.array(masks, dtype=np.float32),
            np.array(labels, dtype=np.float32)[:, np.newaxis],
            defect_types,
        )
