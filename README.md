# TensorEdge-Vision

[![CI](https://github.com/anishkarak4-ux/tensoredge-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/anishkarak4-ux/tensoredge-vision/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.16+](https://img.shields.io/badge/TensorFlow-2.16%2B-orange.svg)](https://tensorflow.org/)

TensorEdge-Vision is a TensorFlow project for finding surface defects such as scratches, cracks, voids and stains. It covers the full path from synthetic training data and a custom training loop to quantized TFLite models and a FastAPI service.

The model gives each image an anomaly score and a heatmap showing where the defect may be. INT8 quantization makes the exported model **3.83x smaller** (9.45 MB to 2.47 MB).

- [How it works](#how-it-works)
- [Benchmarks](#benchmarks)
- [Example output](#example-output)
- [Quick start](#quick-start)
- [API](#api)
- [Tests](#tests)
- [Limitations](#limitations)
- [Repository structure](#repository-structure)

## How it works

```mermaid
flowchart TD
    A["Input image<br/>128 x 128 x 3"] --> B["Encoder<br/>3 residual stages, spatial attention"]
    B --> C["Bottleneck"]
    C --> D["Latent vector<br/>128 values"]
    D --> E["Anomaly score"]
    C --> F["Decoder"]
    B -- "skip connections" --> F
    F --> G["Reconstructed image"]
    A --> H["Reconstruction error"]
    G --> H
    H --> I["Heatmap and defect boxes"]
```

- **Model:** a residual autoencoder with skip connections and spatial attention, written as subclassed Keras layers. A small classification head predicts the anomaly score.
- **Training data:** procedurally generated surfaces, about half with an added defect. The generator also provides labels and masks.
- **Training loop:** a custom `tf.GradientTape` loop with AdamW, warmup and cosine decay, gradient clipping, checkpoints and early stopping. XLA compilation is available but off by default.
- **Localization:** the heatmap is the pixel difference between the input and its reconstruction. OpenCV contours turn it into bounding boxes.
- **Explainability:** a Grad-CAM module shows which regions influenced the anomaly score, for comparison with the reconstruction heatmap.
- **Export:** TFLite models in FP32, FP16 and INT8, plus a SavedModel. INT8 uses post-training quantization calibrated on 100 generated images.

### Loss function

Training minimizes a weighted sum of four losses:

$$\mathcal{L} = 0.5\,\mathcal{L}_{\text{SSIM}} + 0.3\,\mathcal{L}_{\text{L1}} + 0.2\,\mathcal{L}_{\text{focal}} + 0.1\,\mathcal{L}_{\text{latent}}$$

| Loss | Purpose |
| :--- | :--- |
| SSIM | Keeps the structure and texture of the reconstruction close to the input |
| L1 | Reduces the per-pixel reconstruction error |
| Focal | Trains the anomaly score, with more weight on hard examples ($\alpha = 0.75$, $\gamma = 2$) |
| Latent | Pushes the embeddings of different images in a batch apart |

The weights are set in [`configs/default_config.yaml`](configs/default_config.yaml).

## Benchmarks

Measured on a CPU with 4 threads, 60 iterations and one 128 x 128 image at a time:

| Model | Size | Compared with FP32 | Mean latency | p95 latency | Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 9.45 MB | 1.00x | 34.16 ms | 35.93 ms | 29.3 FPS |
| FP16 | 4.76 MB | 1.99x smaller | 34.96 ms | 37.34 ms | 28.6 FPS |
| INT8 | **2.47 MB** | **3.83x smaller** | 144.76 ms | 152.25 ms | 6.9 FPS |

INT8 is the smallest model but was about four times slower than FP32 in this test. FP16 halves the size at almost the same speed. The CPU model wasn't recorded, so run the benchmark on your own hardware before choosing one.

The full results are in [`reports/benchmark_report.md`](reports/benchmark_report.md).

## Example output

![Input images, reconstructions, heatmaps and detected regions for four generated surfaces](reports/demo_heatmaps.png)

From top to bottom: a defect-free surface, a scratch, a crack and a void. The defects stand out in the heatmaps, but some normal texture is boxed too. See [Limitations](#limitations).

## Quick start

```bash
git clone https://github.com/anishkarak4-ux/tensoredge-vision.git
cd tensoredge-vision

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

Trained weights and exported models are included, so you can run the demo straight away:

```bash
# Save example heatmaps to reports/demo_heatmaps.png
python scripts/demo.py

# Measure the TFLite models on your hardware
python scripts/benchmark.py --iterations 100 --threads 4
```

To train and export your own model:

```bash
python scripts/train.py --epochs 15 --samples 800 --batch_size 16
python scripts/export.py
```

## API

Start the service and its web dashboard at `http://localhost:8000`:

```bash
uvicorn tensoredge.serving.app:app --port 8000
```

Or with Docker:

```bash
docker compose up --build
```

> [!IMPORTANT]
> The service doesn't load the trained weights yet. It starts with randomly initialized ones, so its predictions aren't meaningful. Use `scripts/demo.py` to see the trained model.

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Web dashboard with sample surfaces |
| `POST /predict` | Anomaly score and defect boxes for an uploaded image; add `?return_heatmap=true` for the overlay |
| `GET /health` | Service status |
| `GET /metadata` | Model details |
| `GET /metrics` | Request counts and latency percentiles in Prometheus format |

Requests that arrive close together are processed in batches of up to 16, waiting at most 10 ms to fill a batch.

## Tests

```bash
pytest -v tests/
```

The 23 tests cover the layers, losses, model, data pipeline, TFLite export, Grad-CAM, MVTec AD loader and API. GitHub Actions runs them on Python 3.10, 3.11 and 3.12, and also checks linting, model export and the Docker build.

## Limitations

- **Synthetic data only:** the included model was trained on generated surfaces. It hasn't been evaluated on real inspection images.
- **No published accuracy:** `scripts/train.py` prints AUROC, F1 and pixel IoU for its validation set, but no results are saved in this repository. The effect of quantization on accuracy hasn't been measured either.
- **False positives in heatmaps:** each heatmap is scaled to its own range, so even a defect-free image has bright areas and can produce boxes. Use the anomaly score to decide whether an image is defective.
- **MVTec AD isn't connected to training:** the project includes a loader for the MVTec AD dataset, but the training script doesn't use it yet.

## Repository structure

```
tensoredge-vision/
├── configs/       # Model, training and export settings
├── models/        # Checkpoints, SavedModel and TFLite files
├── reports/       # Benchmark results and example output
├── scripts/       # train, export, benchmark and demo
├── tensoredge/
│   ├── core/      # Model, layers, losses and learning rate schedule
│   ├── data/      # Synthetic data, TFRecords, tf.data and MVTec AD loader
│   ├── edge/      # TFLite export and benchmarking
│   ├── engine/    # Training and evaluation
│   ├── serving/   # FastAPI service, batching and dashboard
│   └── utils/     # Grad-CAM, visualization and logging
└── tests/
```

## Author

Anish Karak ([@anishkarak4-ux](https://github.com/anishkarak4-ux))
