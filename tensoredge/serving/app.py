"""
FastAPI Microservice for TensorEdge-Vision.
Features Asynchronous Dynamic Request Batching, Telemetry Metrics,
Pixel-Level Defect Localization, and Real-Time Health Probes.
"""

import io
import os
import time
from contextlib import asynccontextmanager

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from tensoredge.core.model import TensorEdgeAnomalyNet
from tensoredge.data.synthetic import SyntheticDefectGenerator
from tensoredge.serving.batcher import AsyncDynamicBatcher
from tensoredge.serving.schemas import (
    DefectBoundingBox,
    HealthResponse,
    InferenceResponse,
    ModelMetadataResponse,
)
from tensoredge.utils.logger import get_logger
from tensoredge.utils.visualization import (
    encode_image_to_base64,
    extract_defect_bounding_boxes,
    render_anomaly_overlay,
)

logger = get_logger("tensoredge.serving")

# Service Global State
state = {
    "model": None,
    "batcher": None,
    "threshold": 0.35,
    "input_shape": (128, 128, 3),
    "requests_total": 0,
    "anomalies_detected": 0,
    "latencies_ms": [],
    "start_time": time.time(),
}


def run_batch_inference(images: np.ndarray) -> list[dict]:
    """Synchronous batch inference function invoked by dynamic batcher."""
    model = state["model"]
    t0 = time.perf_counter()

    tensor_in = tf.cast(images, tf.float32)
    outputs = model(tensor_in, training=False)
    scores = outputs["anomaly_score"].numpy().flatten()
    heatmaps = model.compute_anomaly_map(tensor_in).numpy()

    t1 = time.perf_counter()
    latency_per_sample_ms = ((t1 - t0) * 1000.0) / max(len(images), 1)

    batch_results = []
    threshold = state["threshold"]

    for i in range(len(images)):
        score = float(scores[i])
        is_anom = bool(score >= threshold)
        hm = heatmaps[i]
        boxes = extract_defect_bounding_boxes(hm, threshold=threshold)

        batch_results.append({
            "is_anomalous": is_anom,
            "anomaly_score": round(score, 4),
            "threshold": threshold,
            "latency_ms": round(latency_per_sample_ms, 2),
            "boxes": boxes,
            "heatmap": hm,
            "image": images[i],
        })

    return batch_results


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown orchestration."""
    logger.info("Initializing TensorEdge-Vision Service...")

    # Instantiate or load model
    model = TensorEdgeAnomalyNet(base_filters=32, latent_dim=128, projection_dim=64)
    # Warm up graph execution
    dummy_input = tf.zeros((1, 128, 128, 3), dtype=tf.float32)
    _ = model(dummy_input, training=False)
    _ = model.compute_anomaly_map(dummy_input)

    state["model"] = model

    # Initialize and start dynamic batcher
    batcher = AsyncDynamicBatcher(
        inference_fn=run_batch_inference,
        max_batch_size=16,
        max_latency_ms=10.0,
    )
    batcher.start()
    state["batcher"] = batcher

    logger.info("TensorEdge-Vision Service initialized successfully.")
    yield

    # Clean shutdown
    logger.info("Shutting down dynamic batcher worker...")
    await batcher.stop()
    logger.info("Shutdown complete.")


app = FastAPI(
    title="TensorEdge-Vision API",
    description="High-Throughput Edge Visual Defect & Anomaly Segmentation Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file serving & Web Dashboard
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

sample_generator = SyntheticDefectGenerator(height=128, width=128, seed=42)


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serves the real-time glassmorphic industrial inspection web dashboard."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "TensorEdge-Vision API is active. Visit /docs for OpenAPI specifications."})


@app.get("/api/sample/{sample_type}", include_in_schema=False)
async def get_preset_sample(sample_type: str):
    """Generates and streams preset inspection surface samples (wafer, alloy, scratch, void, crack, stain)."""
    gen = sample_generator
    surface = gen.generate_surface_texture()

    if sample_type == "wafer_nominal":
        # Force wafer grid
        base = np.zeros((128, 128, 3), dtype=np.float32) + 0.35
        base[::20, :, :] += 0.2
        base[:, ::20, :] += 0.2
        img = np.clip(base + gen.rng.normal(0, 0.02, size=base.shape), 0.0, 1.0)
    elif sample_type == "brushed_metal":
        img = surface
    elif sample_type == "scratch_defect":
        img, _ = gen.inject_scratch(surface)
    elif sample_type == "void_defect":
        img, _ = gen.inject_void(surface)
    elif sample_type == "crack_defect":
        img, _ = gen.inject_crack(surface)
    elif sample_type == "stain_defect":
        img, _ = gen.inject_stain(surface)
    else:
        img, _, _, _ = gen.generate_sample(is_anomalous=True)

    img_uint8 = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(img_uint8)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


def preprocess_image(image_bytes: bytes, target_shape=(128, 128)) -> np.ndarray:
    """Decodes and resizes raw image bytes into normalized RGB float32 array."""
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        pil_img = pil_img.resize(target_shape, Image.Resampling.BILINEAR)
        img_arr = np.array(pil_img, dtype=np.float32) / 255.0
        return img_arr
    except Exception as e:  # noqa: BLE001 - any decode failure is a bad upload
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image file: {e!s}",
        )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Liveness probe reporting model status and runtime engine."""
    return HealthResponse(
        status="healthy",
        model_loaded=state["model"] is not None,
        engine="TensorFlow 2.x (Subclassed XLA Graph)",
        version="1.0.0",
    )


@app.get("/metadata", response_model=ModelMetadataResponse)
async def metadata():
    """Returns model architecture parameters and operating thresholds."""
    model = state["model"]
    total_params = model.count_params() if model else 0
    return ModelMetadataResponse(
        model_name="TensorEdgeAnomalyNet",
        input_shape=list(state["input_shape"]),
        total_parameters=total_params,
        quantization="FP32 Native (Supports TFLite INT8/FP16)",
        operating_threshold=state["threshold"],
    )


@app.post("/predict", response_model=InferenceResponse)
async def predict(
    file: UploadFile = File(...),  # noqa: B008 - standard FastAPI pattern
    return_heatmap: bool = Query(False, description="Include base64 PNG overlay in response"),
):
    """
    Submits an inspection image for real-time anomaly detection and defect localization.
    Dispatches through the asynchronous dynamic batcher for optimal throughput.
    """
    contents = await file.read()
    img_arr = preprocess_image(contents)

    batcher: AsyncDynamicBatcher = state["batcher"]
    result = await batcher.submit(img_arr)

    # Update telemetry counters
    state["requests_total"] += 1
    if result["is_anomalous"]:
        state["anomalies_detected"] += 1
    state["latencies_ms"].append(result["latency_ms"])
    if len(state["latencies_ms"]) > 1000:
        state["latencies_ms"] = state["latencies_ms"][-1000:]

    heatmap_b64 = None
    if return_heatmap:
        overlay = render_anomaly_overlay(result["image"], result["heatmap"])
        heatmap_b64 = encode_image_to_base64(overlay)

    boxes = [DefectBoundingBox(**b) for b in result["boxes"]]

    return InferenceResponse(
        is_anomalous=result["is_anomalous"],
        anomaly_score=result["anomaly_score"],
        threshold=result["threshold"],
        inference_time_ms=result["latency_ms"],
        defect_bounding_boxes=boxes,
        heatmap_base64=heatmap_b64,
    )


@app.get("/metrics")
async def metrics():
    """
    Prometheus-compatible plain text telemetry metrics endpoint.
    Exposes request count, anomaly rate, uptime, and latency percentiles.
    """
    uptime_sec = time.time() - state["start_time"]
    latencies = state["latencies_ms"]
    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    p99 = float(np.percentile(latencies, 99)) if latencies else 0.0

    lines = [
        "# HELP tensoredge_requests_total Total number of inference requests served",
        "# TYPE tensoredge_requests_total counter",
        f"tensoredge_requests_total {state['requests_total']}",
        "# HELP tensoredge_anomalies_total Total anomalous defect instances detected",
        "# TYPE tensoredge_anomalies_total counter",
        f"tensoredge_anomalies_total {state['anomalies_detected']}",
        "# HELP tensoredge_uptime_seconds Total runtime uptime in seconds",
        "# TYPE tensoredge_uptime_seconds gauge",
        f"tensoredge_uptime_seconds {uptime_sec:.2f}",
        "# HELP tensoredge_latency_p50_ms 50th percentile inference latency",
        "# TYPE tensoredge_latency_p50_ms gauge",
        f"tensoredge_latency_p50_ms {p50:.2f}",
        "# HELP tensoredge_latency_p95_ms 95th percentile inference latency",
        "# TYPE tensoredge_latency_p95_ms gauge",
        f"tensoredge_latency_p95_ms {p95:.2f}",
        "# HELP tensoredge_latency_p99_ms 99th percentile inference latency",
        "# TYPE tensoredge_latency_p99_ms gauge",
        f"tensoredge_latency_p99_ms {p99:.2f}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n")
