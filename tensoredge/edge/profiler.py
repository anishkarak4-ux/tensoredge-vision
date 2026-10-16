"""
Hardware Profiler for Edge Inference Engines.
Measures latency distribution (p50, p95, p99), frame throughput (FPS),
memory allocation, and comparative quantization speedups.
"""

from typing import Dict, Any, List, Optional
import time
import os
import psutil
import numpy as np
import tensorflow as tf


class EdgeHardwareProfiler:
    """
    Profiles TFLite runtime performance across quantization variants.
    """

    def __init__(self, num_threads: int = 4):
        self.num_threads = num_threads

    def benchmark_tflite_model(
        self,
        tflite_path: str,
        sample_image: np.ndarray,
        num_warmup: int = 15,
        num_iterations: int = 100,
    ) -> Dict[str, Any]:
        """
        Executes micro-benchmarks on a TFLite model using the standard TensorFlow Lite Interpreter.
        """
        if not os.path.exists(tflite_path):
            raise FileNotFoundError(f"TFLite model not found at {tflite_path}")

        # Initialize interpreter with multi-threading
        interpreter = tf.lite.Interpreter(model_path=tflite_path, num_threads=self.num_threads)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Format test input tensor
        test_tensor = sample_image.astype(input_details[0]["dtype"])
        if len(test_tensor.shape) == 3:
            test_tensor = np.expand_dims(test_tensor, axis=0)

        # Warm-up phase
        for _ in range(num_warmup):
            interpreter.set_tensor(input_details[0]["index"], test_tensor)
            interpreter.invoke()

        # Profiling phase
        latencies_ms: List[float] = []
        process = psutil.Process(os.getpid())
        mem_before_mb = process.memory_info().rss / (1024 * 1024)

        for _ in range(num_iterations):
            t0 = time.perf_counter()
            interpreter.set_tensor(input_details[0]["index"], test_tensor)
            interpreter.invoke()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        mem_after_mb = process.memory_info().rss / (1024 * 1024)

        latencies = np.array(latencies_ms)
        file_size_mb = os.path.getsize(tflite_path) / (1024 * 1024)

        return {
            "model_path": tflite_path,
            "file_size_mb": round(file_size_mb, 2),
            "mean_latency_ms": round(float(np.mean(latencies)), 2),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            "p99_latency_ms": round(float(np.percentile(latencies, 99)), 2),
            "throughput_fps": round(1000.0 / float(np.mean(latencies)), 1),
            "peak_memory_mb": round(mem_after_mb - mem_before_mb, 2),
            "iterations": num_iterations,
        }

    def compare_variants(
        self,
        variants_dict: Dict[str, str],
        sample_image: np.ndarray,
        num_iterations: int = 100,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Runs comparative benchmarking across FP32, FP16, and INT8 models.
        """
        results = {}
        for name, path in variants_dict.items():
            if os.path.exists(path):
                res = self.benchmark_tflite_model(
                    path, sample_image, num_iterations=num_iterations
                )
                results[name] = res

        # Compute relative speedup and compression ratios relative to FP32 if present
        if "fp32" in results:
            fp32_latency = results["fp32"]["mean_latency_ms"]
            fp32_size = results["fp32"]["file_size_mb"]

            for name in results:
                results[name]["latency_speedup"] = round(
                    fp32_latency / max(results[name]["mean_latency_ms"], 1e-6), 2
                )
                results[name]["compression_ratio"] = round(
                    fp32_size / max(results[name]["file_size_mb"], 1e-6), 2
                )

        return results
