"""
TFLite Edge Quantization and Model Compression Engine.
Supports FP32 baseline, Float16 PTQ, and INT8 Calibration-Aware Quantization.
"""

from typing import Dict, Any, Generator, Tuple, Optional, List
import os
import numpy as np
import tensorflow as tf

from tensoredge.core.model import TensorEdgeAnomalyNet, create_inference_signature


class TFLiteEdgeQuantizer:
    """
    Automated model compression and quantization engine for edge deployment.
    """

    def __init__(
        self,
        model: TensorEdgeAnomalyNet,
        input_shape: Tuple[int, int, int] = (128, 128, 3),
    ):
        self.model = model
        self.input_shape = input_shape

    def _get_concrete_func(self):
        """Builds a concrete TensorFlow function with defined input shape for TFLite conversion."""
        serve_fn = create_inference_signature(self.model, self.input_shape)
        concrete_func = serve_fn.get_concrete_function()
        return concrete_func

    def export_fp32(self, output_path: str) -> Dict[str, Any]:
        """Exports unquantized FP32 baseline TFLite model."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        concrete_func = self._get_concrete_func()

        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
        tflite_model = converter.convert()

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        size_bytes = os.path.getsize(output_path)
        return {
            "mode": "fp32",
            "path": output_path,
            "size_bytes": size_bytes,
            "size_mb": size_bytes / (1024 * 1024),
        }

    def export_fp16(self, output_path: str) -> Dict[str, Any]:
        """Exports Float16 post-training quantized TFLite model (~2x compression)."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        concrete_func = self._get_concrete_func()

        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
        tflite_model = converter.convert()

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        size_bytes = os.path.getsize(output_path)
        return {
            "mode": "fp16",
            "path": output_path,
            "size_bytes": size_bytes,
            "size_mb": size_bytes / (1024 * 1024),
        }

    def export_int8(
        self,
        output_path: str,
        calibration_images: np.ndarray,
        num_calibration_samples: int = 100,
    ) -> Dict[str, Any]:
        """
        Exports full INT8 quantized TFLite model using representative dataset calibration (~4x compression).
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        concrete_func = self._get_concrete_func()

        calib_data = calibration_images[:num_calibration_samples].astype(np.float32)

        def representative_dataset_gen() -> Generator[List[np.ndarray], None, None]:
            for i in range(len(calib_data)):
                # Yield single sample with batch dimension: [1, H, W, 3]
                yield [calib_data[i : i + 1]]

        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset_gen
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32

        tflite_model = converter.convert()

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        size_bytes = os.path.getsize(output_path)
        return {
            "mode": "int8",
            "path": output_path,
            "size_bytes": size_bytes,
            "size_mb": size_bytes / (1024 * 1024),
        }
