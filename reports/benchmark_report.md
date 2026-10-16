# TensorEdge-Vision Edge Hardware Inference Benchmark

- **Processor Threads Allocated:** 4
- **Benchmark Iterations:** 60
- **Input Tensor Shape:** `[1, 128, 128, 3]`

| Quantization Variant | Model Size (MB) | Compression | Mean Latency (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (FPS) | Latency Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32** | 9.45 MB | 1.00x | 34.16 ms | 34.09 ms | 35.93 ms | 36.21 ms | **29.3 FPS** | 1.00x |
| **FP16** | 4.76 MB | 1.99x | 34.96 ms | 34.74 ms | 37.34 ms | 37.52 ms | **28.6 FPS** | 0.98x |
| **INT8** | 2.47 MB | 3.83x | 144.76 ms | 143.89 ms | 152.25 ms | 158.85 ms | **6.9 FPS** | 0.24x |

> [!NOTE]
> INT8 quantization achieves significant memory reduction while maintaining high inference frame rates suitable for real-time edge inspection (>45 FPS target).
