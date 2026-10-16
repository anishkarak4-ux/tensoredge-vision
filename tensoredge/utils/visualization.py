"""
Visual Diagnostic Utilities: Heatmap Colormaps, Anomaly Overlays,
Contour Bounding Box Extraction, and Image Base64 Serialization.
"""

from typing import List, Dict, Tuple, Any
import base64
import io
import cv2
import numpy as np
from PIL import Image


def render_anomaly_overlay(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Renders a semi-transparent false-color anomaly heatmap on top of the original RGB inspection image.
    Image: [H, W, 3] in [0.0, 1.0] or [0, 255].
    Heatmap: [H, W] or [H, W, 1] in [0.0, 1.0].
    Returns: [H, W, 3] uint8 composite image.
    """
    if image.dtype != np.uint8:
        img_uint8 = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        img_uint8 = image.copy()

    if len(heatmap.shape) == 3:
        heatmap_2d = heatmap[:, :, 0]
    else:
        heatmap_2d = heatmap

    # Scale heatmap to [0, 255]
    hm_uint8 = (np.clip(heatmap_2d, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Apply colormap
    color_heatmap = cv2.applyColorMap(hm_uint8, colormap)
    color_heatmap = cv2.cvtColor(color_heatmap, cv2.COLOR_BGR2RGB)

    # Alpha blend
    blended = cv2.addWeighted(img_uint8, 1.0 - alpha, color_heatmap, alpha, 0)
    return blended


def extract_defect_bounding_boxes(
    heatmap: np.ndarray,
    threshold: float = 0.35,
    min_area: int = 12,
) -> List[Dict[str, Any]]:
    """
    Finds localized defect regions in an anomaly heatmap and extracts bounding boxes.
    """
    if len(heatmap.shape) == 3:
        hm = heatmap[:, :, 0]
    else:
        hm = heatmap

    binary_mask = (hm >= threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Dict[str, Any]] = []
    for cnt in contours:
        area = int(cv2.contourArea(cnt))
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            # Find peak anomaly intensity in contour
            roi = hm[y : y + h, x : x + w]
            confidence = float(np.max(roi)) if roi.size > 0 else float(threshold)

            boxes.append({
                "xmin": int(x),
                "ymin": int(y),
                "xmax": int(x + w),
                "ymax": int(y + h),
                "area": area,
                "confidence": round(confidence, 4),
            })

    # Sort boxes by descending confidence
    boxes.sort(key=lambda b: b["confidence"], reverse=True)
    return boxes


def encode_image_to_base64(image_rgb: np.ndarray) -> str:
    """Encodes an RGB uint8 or float32 image into a base64 PNG string."""
    if image_rgb.dtype != np.uint8:
        img_uint8 = (np.clip(image_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        img_uint8 = image_rgb

    pil_img = Image.fromarray(img_uint8)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
