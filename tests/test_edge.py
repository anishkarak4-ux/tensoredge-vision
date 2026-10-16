"""
Unit tests for TFLite quantization, export, and runtime inference.
"""

import os
import pytest
import numpy as np
import tensorflow as tf

from tensoredge.core.model import TensorEdgeAnomalyNet
from tensoredge.edge.quantizer import TFLiteEdgeQuantizer
from tensoredge.edge.profiler import EdgeHardwareProfiler


def test_tflite_fp32_export_and_execution(tmp_path):
    model = TensorEdgeAnomalyNet(base_filters=16, latent_dim=32, projection_dim=16)
    dummy = tf.zeros((1, 32, 32, 3), dtype=tf.float32)
    _ = model(dummy, training=False)
    _ = model.compute_anomaly_map(dummy)

    quantizer = TFLiteEdgeQuantizer(model, input_shape=(32, 32, 3))
    export_path = str(tmp_path / "model_fp32.tflite")

    res = quantizer.export_fp32(export_path)
    assert os.path.exists(export_path)
    assert res["size_bytes"] > 0

    # Test execution with TFLite interpreter
    interpreter = tf.lite.Interpreter(model_path=export_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()

    sample = np.random.uniform(0.0, 1.0, size=(1, 32, 32, 3)).astype(np.float32)
    interpreter.set_tensor(input_details[0]["index"], sample)
    interpreter.invoke()

    # Check profiler
    profiler = EdgeHardwareProfiler(num_threads=2)
    bench_res = profiler.benchmark_tflite_model(export_path, sample, num_warmup=2, num_iterations=5)
    assert bench_res["mean_latency_ms"] > 0
    assert bench_res["throughput_fps"] > 0
