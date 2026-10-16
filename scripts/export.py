"""
Model Export Script for TensorEdge-Vision.
Exports trained models into TensorFlow Lite (FP32, FP16, and INT8 calibration)
and TensorFlow SavedModel formats.
"""

import argparse
import os
import yaml
import numpy as np
import tensorflow as tf

from tensoredge.core.model import TensorEdgeAnomalyNet, create_inference_signature
from tensoredge.data.synthetic import SyntheticDefectGenerator
from tensoredge.edge.quantizer import TFLiteEdgeQuantizer
from tensoredge.utils.logger import get_logger

logger = get_logger("tensoredge.export")


def main():
    parser = argparse.ArgumentParser(description="Export TensorEdge-Vision Models")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to YAML config")
    parser.add_argument("--weights", type=str, default="models/checkpoints/final_model_weights.weights.h5", help="Path to weights file")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    img_h = config["data"]["image_height"]
    img_w = config["data"]["image_width"]
    input_shape = (img_h, img_w, 3)

    logger.info("Initializing model architecture...")
    model = TensorEdgeAnomalyNet(
        base_filters=config["model"]["base_filters"],
        latent_dim=config["model"]["latent_dim"],
        projection_dim=config["model"]["projection_dim"],
        use_spatial_attention=config["model"]["use_spatial_attention"],
        dropout_rate=0.0,  # Inference mode
    )

    # Initialize model variables with dummy call
    dummy_input = tf.zeros((1, *input_shape), dtype=tf.float32)
    _ = model(dummy_input, training=False)

    if os.path.exists(args.weights):
        logger.info(f"Loading trained weights from {args.weights}...")
        model.load_weights(args.weights)
    else:
        logger.warning(f"Weights file not found at {args.weights}. Exporting initialized architecture.")

    # Generate calibration data for INT8 quantization
    generator = SyntheticDefectGenerator(height=img_h, width=img_w, seed=123)
    calib_images, _, _, _ = generator.generate_batch(120, anomaly_ratio=0.5)

    quantizer = TFLiteEdgeQuantizer(model, input_shape=input_shape)

    # 1. Export FP32 TFLite
    fp32_path = config["edge"]["export_tflite_fp32_path"]
    logger.info(f"Exporting FP32 TFLite model to {fp32_path}...")
    res_fp32 = quantizer.export_fp32(fp32_path)
    logger.info(f"FP32 Model Size: {res_fp32['size_mb']:.2f} MB ({res_fp32['size_bytes']} bytes)")

    # 2. Export FP16 TFLite
    fp16_path = config["edge"]["export_tflite_fp16_path"]
    logger.info(f"Exporting FP16 TFLite model to {fp16_path}...")
    res_fp16 = quantizer.export_fp16(fp16_path)
    logger.info(f"FP16 Model Size: {res_fp16['size_mb']:.2f} MB ({res_fp16['size_bytes']} bytes)")

    # 3. Export INT8 TFLite with calibration
    int8_path = config["edge"]["export_tflite_int8_path"]
    logger.info(f"Exporting INT8 TFLite model to {int8_path} with representative calibration...")
    res_int8 = quantizer.export_int8(int8_path, calibration_images=calib_images, num_calibration_samples=100)
    logger.info(f"INT8 Model Size: {res_int8['size_mb']:.2f} MB ({res_int8['size_bytes']} bytes)")

    # 4. Export TensorFlow SavedModel
    saved_model_dir = config["edge"]["export_saved_model_dir"]
    logger.info(f"Exporting TensorFlow SavedModel to {saved_model_dir}...")
    serve_fn = create_inference_signature(model, input_shape=input_shape)
    tf.saved_model.save(model, saved_model_dir, signatures={"serving_default": serve_fn})
    logger.info("SavedModel export complete.")

    logger.info("All export targets compiled successfully:")
    logger.info(f"  - FP32: {res_fp32['size_mb']:.2f} MB")
    logger.info(f"  - FP16: {res_fp16['size_mb']:.2f} MB (Compression: {res_fp32['size_bytes'] / res_fp16['size_bytes']:.2f}x)")
    logger.info(f"  - INT8: {res_int8['size_mb']:.2f} MB (Compression: {res_fp32['size_bytes'] / res_int8['size_bytes']:.2f}x)")


if __name__ == "__main__":
    main()
